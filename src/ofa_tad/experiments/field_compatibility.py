"""Learn normal field compatibility from marginal-preserving corruptions."""

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import QuantileTransformer
from torch import nn
from torch.nn import functional as F

from ..final import METHOD as ORIGINAL
from ..metrics import load_results, paired_f1, paired_ranking
from ..paths import ABLATION_RESULTS, FINAL_RESULTS
from ..protocol import MEASURES, SEED_OFFSETS, load_split, normal_partitions, typed_schema, write_json

OUTPUT = ABLATION_RESULTS / 'field_compatibility'
METHOD = 'field_compatibility'
WEIGHT = 0.05
EPOCHS = 25
SPECS = {
    METHOD: (True, True, False),
    'independent_fields': (False, True, False),
    'global_field_swaps': (True, False, False),
    'permuted_swap_labels': (True, True, True),
}
METHODS = (METHOD, ORIGINAL, *[name for name in SPECS if name != METHOD])


class CompatibilityExpert(nn.Module):
    def __init__(self, vocab_sizes, contextual):
        super().__init__()
        self.fields = len(vocab_sizes)
        self.width = 8
        self.embedding = nn.Embedding(sum(vocab_sizes), self.width)
        self.context = (nn.Sequential(nn.Linear(self.fields * self.width, 64), nn.LayerNorm(64), nn.GELU(),
                                      nn.Linear(64, self.fields)) if contextual else None)
        self.local_score = nn.Parameter(torch.empty(self.fields, self.width))
        nn.init.normal_(self.local_score, std=0.1)
        self.register_buffer('offsets', torch.tensor(np.r_[0, np.cumsum(vocab_sizes)[:-1]]))

    def forward(self, values):
        tokens = self.embedding(values + self.offsets)
        logits = (tokens * self.local_score).sum(dim=-1)
        if self.context is not None:
            logits = logits + self.context(tokens.flatten(1))
        return logits


def swaps(clean, clusters, rng):
    """Swap each selected value once, preserving the field histogram and missing positions."""
    corrupt = clean.copy()
    assigned = rng.integers(clean.shape[1], size=len(clean))
    for group in np.unique(clusters):
        for col in range(clean.shape[1]):
            ids = np.flatnonzero((clusters == group) & (assigned == col) & (clean[:, col] > 0))
            corrupt[ids, col] = clean[rng.permutation(ids), col]
    changed = corrupt != clean
    return corrupt, changed


@torch.inference_mode()
def compatibility_score(net, values):
    net.eval()
    field_scores = [net(batch) for batch in torch.from_numpy(values).split(1024)]
    return torch.logsumexp(torch.cat(field_scores), dim=1).numpy()


def train_expert(clean, fit_clusters, monitor, validation, vocab_sizes, seed, contextual, local, permute):
    torch.manual_seed(seed)
    net = CompatibilityExpert(vocab_sizes, contextual)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.01)
    best, state = -np.inf, None
    history = []
    data_rng = np.random.default_rng(seed + 20000)
    label_rng = np.random.default_rng(seed + 30000)
    for epoch in range(1, EPOCHS + 1):
        train, targets = swaps(clean, fit_clusters if local else np.zeros_like(fit_clusters), data_rng)
        if permute:
            targets = np.take_along_axis(targets, label_rng.permuted(
                np.broadcast_to(np.arange(len(clean))[:, None], targets.shape), axis=0), axis=0)
        rows = torch.from_numpy(train)
        targets = torch.from_numpy(targets).float()
        positive_weight = (targets.numel() - targets.sum()) / targets.sum().clamp_min(1)
        net.train()
        for batch in torch.randperm(len(clean)).split(128):
            optimizer.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(net(rows[batch]), targets[batch], pos_weight=positive_weight)
            loss.backward()
            optimizer.step()

        normal = compatibility_score(net, monitor)
        novel = compatibility_score(net, validation)
        ap = average_precision_score(np.r_[np.zeros(len(normal)), np.ones(len(novel))], np.r_[normal, novel])
        history.append({'epoch': epoch, 'monitor_ap': ap})
        if ap > best:
            best, state, selected = ap, copy.deepcopy(net.state_dict()), history[-1]
    net.load_state_dict(state)
    return net, selected, history


def run_split(split, offsets, root):
    frame, truth, partitions = load_split(split)
    reference, fit, monitor = normal_partitions(partitions['train'], split)
    codes, schema = typed_schema(frame, np.r_[reference, fit])
    vocab_sizes = [info['classes'] + 1 for info in schema.values()]
    codes += 1
    offsets_one_hot = np.r_[0, np.cumsum(vocab_sizes)[:-1]]
    one_hot = np.zeros((len(codes), sum(vocab_sizes)), dtype=np.float32)
    np.put_along_axis(one_hot, codes + offsets_one_hot, 1, axis=1)
    kmeans = MiniBatchKMeans(n_clusters=5, n_init=3, batch_size=256, random_state=141 + split)
    fit_clusters = kmeans.fit_predict(one_hot[fit])
    valid_clusters = kmeans.predict(one_hot[monitor])
    corrupted, mask = swaps(codes[monitor], valid_clusters, np.random.default_rng(434 + split))
    proxy = corrupted[mask.any(axis=1)]
    ids = partitions['pool'] + 1
    for offset in offsets:
        seed = 543 + split + offset
        path = Path(f'split_{split:02d}') / f'seed_{seed}'
        with np.load(FINAL_RESULTS / path / 'scores.npz', allow_pickle=False) as original:
            np.testing.assert_array_equal(ids, original['row_number'])
            original_scores = original[ORIGINAL]
        scores = {ORIGINAL: original_scores}
        anchor = original_scores / 4 + 0.5
        experts, selected, curves = {}, {}, []
        for name, options in SPECS.items():
            expert, best, history = train_expert(codes[fit], fit_clusters, codes[monitor], proxy,
                                                vocab_sizes, seed, *options)
            normal = compatibility_score(expert, codes[fit])
            pool = compatibility_score(expert, codes[partitions['pool']])
            scaler = QuantileTransformer(n_quantiles=1000, output_distribution='uniform', subsample=None)
            scaler.fit(normal[:, None])
            percentile = scaler.transform(pool[:, None]).ravel()
            scores[name] = (1 - WEIGHT) * anchor + WEIGHT * percentile
            experts[name] = expert
            selected[name] = best
            curves.extend(dict(method=name, **row) for row in history)
            print(f'Split {split}, seed {seed}, {name}, epoch {best["epoch"]}', flush=True)
        out = root / path
        out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out / 'scores.npz', row_number=ids, **scores)
        probe = synthetic_probe(experts, codes, partitions['pool'], truth, kmeans, offsets_one_hot, split)
        write_json(out / 'training.json', {'split': split, 'seed': seed, 'fusion_weight': WEIGHT,
                                           'monitor_corruptions': len(proxy), 'selected': selected, 'probe': probe})
        pd.DataFrame(curves).to_csv(out / 'training_curve.csv', index=False)


def synthetic_probe(experts, codes, pool, truth, kmeans, offsets_one_hot, split):
    """Evaluate completed checkpoints on fresh swaps in official test normals."""
    normal = codes[pool[~truth[pool]]]
    cluster_input = np.zeros((len(normal), kmeans.n_features_in_), dtype=np.float32)
    np.put_along_axis(cluster_input, normal + offsets_one_hot, 1, axis=1)
    local = kmeans.predict(cluster_input)
    altered, mask = swaps(normal, local, np.random.default_rng(901 + split))
    changed = mask.any(axis=1)
    actual = np.r_[np.zeros(len(normal)), np.ones(changed.sum())]
    results = []
    for name, expert in experts.items():
        clean_scores = compatibility_score(expert, normal)
        altered_scores = compatibility_score(expert, altered[changed])
        all_scores = np.r_[clean_scores, altered_scores]
        contrast = altered_scores - clean_scores[changed]
        results.append({'method': name, 'normal': len(normal), 'altered': int(changed.sum()),
                        'ap': average_precision_score(actual, all_scores),
                        'roc_auc': roc_auc_score(actual, all_scores),
                        'pair_concordance': float(np.mean((contrast > 0) + 0.5 * (contrast == 0)))})
    return results


def summarize(root):
    entries, orders, labels = load_results(root, METHODS)
    assert len(entries) == len(METHODS) * 15
    stats = entries.groupby('method')[list(MEASURES)].mean().loc[list(METHODS)]
    per_split = entries.groupby(['method', 'split'])[list(MEASURES)].mean()
    entries.to_csv(root / 'metrics_by_split_seed.csv', index=False)
    stats.to_csv(root / 'metrics_summary.csv')
    per_split.subtract(per_split.loc[METHOD], level='split').to_csv(root / 'paired_deltas_by_split.csv')
    paired_f1(orders, labels, METHODS).to_csv(root / 'f1_paired_bootstrap.csv', index=False)
    ranking = paired_ranking(root, METHODS, labels)
    for metric, group in ranking.groupby('metric', sort=False):
        np.testing.assert_allclose(group.delta, stats[metric] - stats.loc[METHOD, metric], atol=1e-14)
    ranking.to_csv(root / 'ranking_paired_bootstrap.csv', index=False)
    probe = []
    for path in sorted(root.glob('split_*/seed_*/training.json')):
        data = json.loads(path.read_text())
        probe.extend(dict(split=data['split'], seed=data['seed'], **record) for record in data['probe'])
    pd.DataFrame(probe).to_csv(root / 'synthetic_probe_by_split_seed.csv', index=False)
    print(stats.to_string(float_format=lambda value: f'{value:.6f}'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', type=int, choices=range(5))
    parser.add_argument('--seed-offset', type=int, choices=SEED_OFFSETS)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--summarize-only', action='store_true')
    args = parser.parse_args()
    if args.summarize_only and (args.split is not None or args.seed_offset is not None):
        parser.error('--summarize-only expects every run')
    if args.seed_offset is not None and args.split is None:
        parser.error('--seed-offset requires --split')
    torch.set_num_threads(1)
    if not args.summarize_only:
        splits = range(5) if args.split is None else (args.split,)
        offsets = SEED_OFFSETS if args.seed_offset is None else (args.seed_offset,)
        for split in splits:
            run_split(split, offsets, args.output)
    if args.split is None:
        summarize(args.output)


if __name__ == '__main__':
    main()
