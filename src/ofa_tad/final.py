"""Train and evaluate OFA-TAD with an 80/160-neighbor anchor and centered rank profiles."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .metrics import load_results
from .model import score, train
from .paths import FINAL_RESULTS as OUTPUT, display_path
from .profiles import PROFILE_RANKS, VIEWS, prepare_split
from .protocol import (CSV_SHA256, MEASURES, METRIC_CODE, SEED_OFFSETS, SOURCE, SPLIT_CODE,
                       official_splits, write_json)

METHOD = 'ofa_multiscale'
CAP = 0.12
ANCHOR_WEIGHTS = (0.30, 0.30, 0.30, 0.10)


def multiscale_anchor(profiles, wider=True, weights=ANCHOR_WEIGHTS):
    weights = torch.tensor(weights, dtype=profiles['anchor_distances']['fit'].dtype)
    result = {}
    for group, distances in profiles['anchor_distances'].items():
        local, broad = distances.unbind(dim=2)
        view_scores = (local + broad) / 2 if wider else local
        result[group] = view_scores @ weights
    return result


def run_split(split, offsets, root):
    ids, profiles, audit = prepare_split(split)
    anchor = multiscale_anchor(profiles)
    inputs = profiles['ranked_profiles']
    for offset in offsets:
        seed = 543 + split + offset
        model, best, history = train(inputs, anchor, CAP, seed)
        output = root / f'split_{split:02d}' / f'seed_{seed}'
        output.mkdir(parents=True, exist_ok=True)
        scores = score(model, inputs['pool'], anchor['pool'])
        np.savez_compressed(output / 'scores.npz', row_number=ids, **{METHOD: scores})
        torch.save(model.state_dict(), output / 'model.pt')
        pd.DataFrame(history).to_csv(output / 'training_curve.csv', index=False)
        write_json(output / 'training.json', {'split': split, 'seed': seed, 'anchor_neighbors': [80, 160],
                                             'anchor_weights': ANCHOR_WEIGHTS, 'expert_ranks': PROFILE_RANKS,
                                             'center_expert_profiles': True, 'views': VIEWS, 'correction_cap': CAP,
                                             'checkpoint': best, 'csv_sha256': CSV_SHA256, **audit})
        print(f'Split {split}, seed {seed}, selected epoch {best["epoch"]}', flush=True)


def summarize(root):
    entries, _, labels = load_results(root, (METHOD,))
    assert len(entries) == 15 and not entries.duplicated(['split', 'seed', 'method']).any()
    summary = entries.groupby('method')[list(MEASURES)].mean()
    per_split = entries.groupby(['split', 'method'])[list(MEASURES)].mean()
    entries.to_csv(root / 'metrics_by_split_seed.csv', index=False)
    per_split.to_csv(root / 'metrics_by_split.csv')
    summary.to_csv(root / 'metrics_summary.csv')
    splits = [{'split': split, 'train_rows': len(train_rows), 'test_rows': len(test),
               'test_fraud': int(labels[test].sum()),
               'official_test_order_sha256': hashlib.sha256((test + 1).astype('<i8').tobytes()).hexdigest()}
              for split, (train_rows, test) in enumerate(official_splits(labels))]
    write_json(root / 'paper_split_audit.json', {'data': display_path(SOURCE), 'csv_sha256': CSV_SHA256,
                                               'official_split_code': SPLIT_CODE,
                                               'official_metric_code': METRIC_CODE, 'splits': splits})
    print(summary.to_string(float_format=lambda value: f'{value:.6f}'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', type=int, choices=range(5))
    parser.add_argument('--seed-offset', type=int, choices=SEED_OFFSETS)
    parser.add_argument('--output', type=Path, default=OUTPUT)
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
            run_split(split, offsets, args.output)
    if args.split is None:
        summarize(args.output)


if __name__ == '__main__':
    main()
