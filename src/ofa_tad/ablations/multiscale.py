"""Train matched ablations of the 80/160-neighbor OFA-TAD model."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..final import CAP, METHOD, multiscale_anchor
from ..metrics import load_results, paired_f1
from ..model import AnchoredMixture, score, train
from ..paths import ABLATION_RESULTS, FINAL_RESULTS
from ..perturbations import RECIPES
from ..profiles import prepare_split
from ..protocol import MEASURES, SEED_OFFSETS, write_json

TRAINED = {
    'equal_gate_retrained': {'use_gate': False},
    'mean_pool': {'use_attention': False},
    'no_position': {'use_position': False},
    'no_centering': {'shape': False},
    'nearby_expert': {},
    'anchor_80': {},
    'uniform_anchor': {},
    'no_cap': {},
    'no_anchor': {'use_anchor': False},
    **{f'no_{recipe}': {'recipe': f'no_{recipe}'} for recipe in RECIPES},
}
METHODS = (METHOD, 'distance_only', *TRAINED)


def run_split(split, offsets, root, final_root):
    ids, profiles, audit = prepare_split(split, ablate=True)
    anchor = multiscale_anchor(profiles)
    anchors = {'anchor_80': multiscale_anchor(profiles, wider=False),
               'uniform_anchor': multiscale_anchor(profiles, weights=(0.25,) * 4)}
    ranked = profiles['ranked_profiles']
    for offset in offsets:
        seed = 543 + split + offset
        path = Path(f'split_{split:02d}') / f'seed_{seed}'
        original = final_root / path
        with np.load(original / 'scores.npz', allow_pickle=False) as saved:
            np.testing.assert_array_equal(ids, saved['row_number'])
            full_scores = saved[METHOD]
        full = AnchoredMixture(CAP, shape=True)
        full.load_state_dict(torch.load(original / 'model.pt', map_location='cpu', weights_only=True))
        np.testing.assert_array_equal(score(full, ranked['pool'], anchor['pool']), full_scores)
        scores = {
            METHOD: full_scores,
            'distance_only': anchor['pool'].numpy(),
        }
        selected = {}
        for name, options in TRAINED.items():
            inputs = profiles['nearby_profiles'] if name == 'nearby_expert' else ranked
            base = anchors.get(name, anchor)
            cap = None if name == 'no_cap' else CAP
            model, selected[name], _ = train(inputs, base, cap, seed, **options)
            scores[name] = score(model, inputs['pool'], base['pool'])
            print(f'Split {split}, seed {seed}, {name}, epoch {selected[name]["epoch"]}', flush=True)
        out = root / path
        out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out / 'scores.npz', row_number=ids, **scores)
        write_json(out / 'training.json', {'split': split, 'seed': seed, 'selected_epochs': selected,
                                           'recipe_ablations': audit['recipe_ablations']})


def summarize(root):
    entries, orders, labels = load_results(root, METHODS)
    assert len(entries) == 15 * len(METHODS)
    assert not entries.duplicated(['split', 'seed', 'method']).any()
    stats = entries.groupby('method')[list(MEASURES)].mean().loc[list(METHODS)]
    per_split = entries.groupby(['method', 'split'])[list(MEASURES)].mean()
    deltas = per_split.subtract(per_split.loc[METHOD], level='split')
    intervals = paired_f1(orders, labels, METHODS)
    np.testing.assert_allclose(intervals.f1_delta_pp, 100 * (stats.f1 - stats.loc[METHOD, 'f1']), atol=1e-12)
    stats.to_csv(root / 'metrics_summary.csv')
    entries.to_csv(root / 'metrics_by_split_seed.csv', index=False)
    deltas.to_csv(root / 'paired_deltas_by_split.csv')
    intervals.to_csv(root / 'f1_paired_bootstrap.csv', index=False)
    print(stats.to_string(float_format=lambda value: f'{value:.6f}'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', type=int, choices=range(5))
    parser.add_argument('--seed-offset', type=int, choices=SEED_OFFSETS)
    parser.add_argument('--output', type=Path, default=ABLATION_RESULTS)
    parser.add_argument('--final-output', type=Path, default=FINAL_RESULTS)
    parser.add_argument('--summarize-only', action='store_true')
    args = parser.parse_args()
    if args.summarize_only and (args.split is not None or args.seed_offset is not None):
        parser.error('--summarize-only reads all five splits and cannot be combined with a split or seed')
    if args.seed_offset is not None and args.split is None:
        parser.error('--seed-offset requires --split')
    torch.set_num_threads(1)
    if not args.summarize_only:
        splits = range(5) if args.split is None else (args.split,)
        offsets = SEED_OFFSETS if args.seed_offset is None else (args.seed_offset,)
        for split in splits:
            run_split(split, offsets, args.output, args.final_output)
    if args.split is None:
        summarize(args.output)


if __name__ == '__main__':
    main()
