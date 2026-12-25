"""Run matched classical baselines and audit the paper's review queues."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor

from ..final import CAP, METHOD
from ..metrics import load_results, paired_f1, paired_ranking
from ..paths import ABLATION_RESULTS, FINAL_RESULTS, RESULTS
from ..profiles import encode_fields, top_distances, view_matrices
from ..protocol import MEASURES, SEED_OFFSETS, load_split, normal_partitions, typed_schema

METHODS = (METHOD, 'distance_only', 'knn_standard', 'knn_minmax', 'lof_standard', 'isolation_forest')
QUOTAS = np.unique(np.r_[100:1501:10, 250, 500, 750, 923, 1000, 1500])


def run_split(split, output):
    frame, _, partition = load_split(split)
    reference, fit, _ = normal_partitions(partition['train'], split)
    schema_ids = np.r_[reference, fit]
    buckets, schema = typed_schema(frame, schema_ids)
    codes, grids = encode_fields(frame, buckets, schema, schema_ids)
    views = view_matrices(codes, codes[schema_ids], grids, schema)
    pool = partition['pool']
    base = {}
    for view in ('standard', 'minmax'):
        distances = top_distances(views[view][pool], views[view][reference], 160)
        base[f'knn_{view}'] = (distances[:, :80].mean(axis=1) + distances.mean(axis=1)) / 2
    train, test = views['standard'][reference], views['standard'][pool]
    # Novelty mode scores only queries outside the fitted reference database.
    lof = LocalOutlierFactor(n_neighbors=80, novelty=True, metric='euclidean', n_jobs=1).fit(train)
    base['lof_standard'] = -lof.score_samples(test)

    for offset in SEED_OFFSETS:
        seed = 543 + split + offset
        path = Path(f'split_{split:02d}') / f'seed_{seed}'
        forest = IsolationForest(n_estimators=200, max_samples=256, random_state=seed, n_jobs=1).fit(train)
        with np.load(FINAL_RESULTS / path / 'scores.npz', allow_pickle=False) as main, \
             np.load(ABLATION_RESULTS / path / 'scores.npz', allow_pickle=False) as ablation:
            np.testing.assert_array_equal(main['row_number'], pool + 1)
            np.testing.assert_array_equal(ablation['row_number'], pool + 1)
            np.testing.assert_array_equal(main[METHOD], ablation[METHOD])
            anchor, full = ablation['distance_only'], main[METHOD]
        assert np.max(np.abs(full - 4 * (anchor - 0.5))) <= CAP + 1e-7
        run = output / path
        run.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(run / 'scores.npz', row_number=pool + 1, **base,
                            **{METHOD: full, 'distance_only': anchor,
                               'isolation_forest': -forest.score_samples(test)})
    print(f'Finished split {split}', flush=True)


def queue_metrics(entries, orders, labels):
    # load_results preserves the published top-923 tie selection. Taking prefixes
    # of the resulting order gives nested queues for all other budgets.
    hits = labels[orders[..., :QUOTAS[-1]]].cumsum(axis=2)[..., QUOTAS - 1]
    positive_count = labels[orders[:, 0, :]].sum(axis=1)
    rows, changes = [], []
    run_ids = entries.loc[entries.method.eq(METHOD), ['split', 'seed']]
    for run, (split, seed) in enumerate(run_ids.itertuples(index=False, name=None)):
        for method_i, method in enumerate(METHODS):
            rows.extend({'split': split, 'seed': seed, 'method': method, 'quota': quota,
                         'caught': count, 'precision': count / quota,
                         'recall': count / positive_count[run]}
                        for quota, count in zip(QUOTAS, hits[run, method_i], strict=True))
        for quota in (250, 500, 923, 1500):
            full, anchor = orders[run, :2, :quota]
            common, full_only, anchor_only = (np.intersect1d(full, anchor), np.setdiff1d(full, anchor),
                                              np.setdiff1d(anchor, full))
            changes.append({'split': split, 'seed': seed, 'quota': quota, 'shared_rows': len(common),
                            'jaccard': len(common) / (2 * quota - len(common)),
                            'fraud_added': labels[full_only].sum(),
                            'fraud_displaced': labels[anchor_only].sum()})
    return pd.DataFrame(rows), pd.DataFrame(changes)


def summarize(output):
    entries, orders, labels = load_results(output, METHODS)
    expected = pd.read_csv(FINAL_RESULTS / 'metrics_by_split_seed.csv')
    observed = entries.loc[entries.method.eq(METHOD)]
    np.testing.assert_allclose(observed[list(MEASURES)], expected[list(MEASURES)], atol=1e-12)
    queues, overlap = queue_metrics(entries, orders, labels)
    quota = queues.loc[queues.quota.eq(923)]
    np.testing.assert_allclose(quota.caught.to_numpy(), entries.caught.to_numpy())
    means = entries.groupby('method')[list(MEASURES)].mean().loc[list(METHODS)]
    entries.to_csv(output / 'metrics_by_split_seed.csv', index=False)
    means.to_csv(output / 'metrics_summary.csv')
    queues.to_csv(output / 'queues_by_split_seed.csv', index=False)
    queues.groupby(['method', 'quota'])[['caught', 'precision', 'recall']].mean().to_csv(
        output / 'queues_summary.csv')
    overlap.to_csv(output / 'queue_overlap_by_split_seed.csv', index=False)
    paired_f1(orders, labels, METHODS).to_csv(output / 'f1_paired_bootstrap.csv', index=False)
    paired_ranking(output, METHODS, labels).to_csv(output / 'ranking_paired_bootstrap.csv', index=False)
    print(means.to_string(float_format=lambda value: f'{value:.6f}'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=RESULTS / 'paper_evaluation')
    parser.add_argument('--summarize-only', action='store_true')
    args = parser.parse_args()
    if not args.summarize_only:
        for split in range(5):
            run_split(split, args.output)
    summarize(args.output)


if __name__ == '__main__':
    main()
