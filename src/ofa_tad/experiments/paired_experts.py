"""Train joint-rank experts using anchor-matched pseudo-anomaly pairs."""

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.nn import functional as F

from ..final import METHOD as ORIGINAL, multiscale_anchor
from ..metrics import load_results, paired_f1, paired_ranking
from ..model import AnchoredMixture, ENTROPY, EPOCHS, score
from ..paths import ABLATION_RESULTS, FINAL_RESULTS
from ..profiles import VIEWS, prepare_split
from ..protocol import MEASURES, SEED_OFFSETS, write_json

OUTPUT = ABLATION_RESULTS / 'paired_experts'
DRAWS = 5
CAP = 0.24
METHOD = 'matched_profile_experts'
SPECS = {
    METHOD: ('matched', True, False),
    'attention_only': ('matched', False, False),
    'unmatched_perturbations': ('random', True, False),
    'permuted_pair_labels': ('matched', True, True),
}
METHODS = (METHOD, 'distance_only', ORIGINAL, *[key for key in SPECS if key != METHOD])


def draw_pairs(profiles, anchors, clean, base):
    names = [base, *(f'{base}_{i}' for i in range(1, DRAWS))]
    candidates = torch.stack([anchors[name] for name in names])
    closest = (candidates - anchors[clean]).abs().argmin(dim=0)
    rows = torch.arange(len(closest))
    samples = torch.stack([profiles[name] for name in names])
    return {'matched': (samples[closest, rows], candidates[closest, rows]),
            'random': (profiles[base], anchors[base])}


def monitor_metrics(net, clean, alternatives):
    normal = score(net, *clean)
    labels = np.r_[np.zeros(len(normal)), np.ones(len(normal))]
    metrics = {}
    for name, pair in alternatives.items():
        fake = score(net, *pair)
        all_scores = np.r_[normal, fake]
        metrics[f'{name}_ap'] = average_precision_score(labels, all_scores)
        metrics[f'{name}_auc'] = roc_auc_score(labels, all_scores)
        metrics[f'{name}_concordance'] = float(np.mean((fake > normal) + 0.5 * (fake == normal)))
    metrics['criterion'] = (metrics['matched_auc'] + metrics['matched_ap']) / 2
    return metrics


def train_pairs(clean, fake, monitor, monitors, seed, profile_context, permute, cap=CAP):
    torch.manual_seed(seed)
    net = AnchoredMixture(cap, shape=True, profile_context=profile_context)
    optimizer = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.01)
    normal_x, normal_anchor = clean
    fake_x, fake_anchor = fake
    count = len(normal_anchor)
    orientation = torch.ones(count)
    if permute:
        generator = torch.Generator().manual_seed(seed + 40000)
        orientation[torch.randperm(count, generator=generator)[:count // 2]] = -1

    tail = torch.quantile(normal_anchor, 0.8)
    emphasis = 1 + torch.sigmoid((normal_anchor - tail) / 0.1)
    initial = {'epoch': 0, **monitor_metrics(net, monitor, monitors)}
    history = [initial]
    selected, checkpoint = initial, copy.deepcopy(net.state_dict())
    for epoch in range(1, EPOCHS + 1):
        net.train()
        for idx in torch.randperm(count).split(128):
            x = torch.cat((normal_x[idx], fake_x[idx]))
            anchor = torch.cat((normal_anchor[idx], fake_anchor[idx]))
            logits, weights = net(x, anchor)
            normal_logit, fake_logit = logits.chunk(2)
            diff = (fake_logit - normal_logit) * orientation[idx]
            loss = (F.softplus(-6 * diff) * emphasis[idx]).mean()
            residual = logits - 4 * (anchor - 0.5)
            loss += 0.5 * residual.square().mean()
            usage = weights.mean(0).clamp_min(1e-8)
            loss += ENTROPY * (usage * (len(VIEWS) * usage).log()).sum()
            loss += 0.025 * (weights * (len(VIEWS) * weights.clamp_min(1e-8)).log()).sum(1).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

        row = {'epoch': epoch, **monitor_metrics(net, monitor, monitors)}
        history.append(row)
        if row['criterion'] > selected['criterion']:
            selected, checkpoint = row, copy.deepcopy(net.state_dict())
    net.load_state_dict(checkpoint)
    return net, selected, history


def run_split(split, offsets, root):
    ids, profiles, _ = prepare_split(split, perturbation_draws=DRAWS)
    anchors = multiscale_anchor(profiles)
    ranked = profiles['ranked_profiles']
    clean = (ranked['fit'], anchors['fit'])
    monitor = (ranked['monitor'], anchors['monitor'])
    pairs = draw_pairs(ranked, anchors, 'fit', 'mild')
    monitors = draw_pairs(ranked, anchors, 'monitor', 'monitor_mild')
    gaps = {group: {name: float((pair[1] - normal).abs().mean()) for name, pair in examples.items()}
            for group, normal, examples in [('fit', clean[1], pairs), ('monitor', monitor[1], monitors)]}
    for offset in offsets:
        seed = 543 + split + offset
        path = Path(f'split_{split:02d}') / f'seed_{seed}'
        with np.load(FINAL_RESULTS / path / 'scores.npz', allow_pickle=False) as original:
            np.testing.assert_array_equal(ids, original['row_number'])
            scores = {ORIGINAL: original[ORIGINAL], 'distance_only': anchors['pool'].numpy()}
        out = root / path
        out.mkdir(parents=True, exist_ok=True)
        configurations, records = {}, []
        for name, (kind, context, permute) in SPECS.items():
            net, best, history = train_pairs(clean, pairs[kind], monitor, monitors, seed, context, permute)
            scores[name] = score(net, ranked['pool'], anchors['pool'])
            configurations[name] = best
            records.extend(dict(method=name, **row) for row in history)
            print(f'Split {split}, seed {seed}, {name}, epoch {best["epoch"]}', flush=True)
        np.savez_compressed(out / 'scores.npz', row_number=ids, **scores)
        write_json(out / 'training.json', {'split': split, 'seed': seed, 'draws': DRAWS, 'cap': CAP,
                                           'selected': configurations, 'mean_anchor_gap': gaps})
        pd.DataFrame(records).to_csv(out / 'training_curve.csv', index=False)


def summarize(root):
    entries, orders, labels = load_results(root, METHODS)
    assert len(entries) == len(METHODS) * 15
    stats = entries.groupby('method')[list(MEASURES)].mean().loc[list(METHODS)]
    per_split = entries.groupby(['method', 'split'])[list(MEASURES)].mean()
    stats.to_csv(root / 'metrics_summary.csv')
    entries.to_csv(root / 'metrics_by_split_seed.csv', index=False)
    per_split.subtract(per_split.loc[METHOD], level='split').to_csv(root / 'paired_deltas_by_split.csv')
    paired_f1(orders, labels, METHODS).to_csv(root / 'f1_paired_bootstrap.csv', index=False)
    ranking = paired_ranking(root, METHODS, labels)
    for metric, group in ranking.groupby('metric', sort=False):
        np.testing.assert_allclose(group.delta, stats[metric] - stats.loc[METHOD, metric], atol=1e-14)
    ranking.to_csv(root / 'ranking_paired_bootstrap.csv', index=False)
    proxy = []
    for record in sorted(root.glob('split_*/seed_*/training.json')):
        data = json.loads(record.read_text())
        for name, selection in data['selected'].items():
            proxy.append({'split': data['split'], 'seed': data['seed'], 'method': name,
                          **selection, **{f'{g}_{k}_gap': v for g, info in data['mean_anchor_gap'].items()
                                          for k, v in info.items()}})
    pd.DataFrame(proxy).to_csv(root / 'monitor_by_split_seed.csv', index=False)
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
