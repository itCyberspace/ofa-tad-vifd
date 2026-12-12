"""Align score archives and summarize paired VIFD rankings."""

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from .protocol import SEED_OFFSETS, at_quota, load_split, official_splits


def load_results(root, methods):
    _, labels, _ = load_split(0)
    results, paired_orders = [], []
    for split, (_, test) in enumerate(official_splits(labels)):
        rng = np.random.RandomState(42 + split)
        test = test[rng.permutation(len(test))]
        actual = labels[test]
        k = int(actual.sum())
        assert (len(test), k) == (8172, 923)
        for seed_offset in SEED_OFFSETS:
            seed = 543 + split + seed_offset
            run = root / f'split_{split:02d}' / f'seed_{seed}'
            with np.load(run / 'scores.npz', allow_pickle=False) as data:
                ids = data['row_number']
                np.testing.assert_array_equal(ids, np.sort(test) + 1)
                order = np.searchsorted(ids, test + 1)
                scores = {name: data[name][order] for name in methods}
            ranked_ids = []
            for method, values in scores.items():
                picked = np.argpartition(values, -k)[-k:]
                ranks = np.full(len(test), k + 1)
                ranks[picked] = 1
                results.append({'split': split, 'seed': seed, 'seed_offset': seed_offset, 'method': method,
                                'ap': average_precision_score(actual, values), 'roc_auc': roc_auc_score(actual, values),
                                **at_quota(actual, ranks, k)})
                # Preserve the official selection if equal scores straddle its cutoff.
                ranked_ids.append(test[np.lexsort((ranks, -values))])
            paired_orders.append(ranked_ids)
    return pd.DataFrame(results), np.asarray(paired_orders), labels


def paired_f1(orders, labels, methods, draws=1000):
    """Case-stratified bootstrap shared across seeds, splits and methods."""
    union = np.unique(orders[::len(SEED_OFFSETS), 0])
    strata = [union[labels[union] == cls] for cls in (False, True)]
    # Every split includes all 923 positives, so stratification preserves each split's quota.
    k = len(strata[1])
    base = orders[:, :, :k]
    centered = labels[base].sum(axis=2).mean(axis=0) / k
    rng = np.random.default_rng(65112)
    prefix = orders[:, :, :k+250]
    prefix_truth = labels[prefix]
    distribution = []
    for _ in range(draws):
        weights = np.zeros(len(labels), dtype=np.int16)
        for pool in strata:
            weights[pool] = np.bincount(rng.integers(len(pool), size=len(pool)), minlength=len(pool))
        counts = weights[prefix]
        correct = prefix_truth
        totals = counts.cumsum(axis=2, dtype=np.int32)
        if (totals[:, :, -1] < k).any():
            counts, correct = weights[orders], labels[orders]
            totals = counts.cumsum(axis=2, dtype=np.int32)
        consumed = np.clip(k - (totals - counts), 0, counts)
        f1 = (consumed * correct).sum(axis=2).mean(axis=0) / k
        distribution.append(100 * (f1 - f1[0]))
    low, high = np.quantile(distribution, [0.025, 0.975], axis=0)
    return pd.DataFrame({'method': methods, 'f1_delta_pp': 100 * (centered - centered[0]),
                         'lower95_pp': low, 'upper95_pp': high})
