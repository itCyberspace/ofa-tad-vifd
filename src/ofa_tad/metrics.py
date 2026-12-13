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


def paired_ranking(root, methods, labels, draws=1000):
    """Bootstrap AP and AUC differences with shared case weights and exact tie handling."""
    ids, first, last = [], [], []
    for split, (_, test) in enumerate(official_splits(labels)):
        for offset in SEED_OFFSETS:
            seed = 543 + split + offset
            with np.load(root / f'split_{split:02d}' / f'seed_{seed}' / 'scores.npz', allow_pickle=False) as saved:
                for method in methods:
                    scores = saved[method]
                    order = np.argsort(-scores, kind='stable')
                    sorted_scores = scores[order]
                    ids.append(saved['row_number'][order] - 1)
                    boundary = sorted_scores[:-1] != sorted_scores[1:]
                    index = np.arange(len(test))
                    first.append(np.maximum.accumulate(np.where(np.r_[True, boundary], index, 0)))
                    last.append(np.minimum.accumulate(np.where(np.r_[boundary, True], index, len(test) - 1)[::-1])[::-1])
    ids, first, last = map(np.asarray, (ids, first, last))
    positive = labels[ids]

    def measure(weights):
        cases = weights[ids]
        true_pos = cases * positive
        cum_pos = true_pos.cumsum(axis=1, dtype=np.int32)
        cum_all = cases.cumsum(axis=1, dtype=np.int32)
        cum_neg = cum_all - cum_pos
        pos_end = np.take_along_axis(cum_pos, last, axis=1)
        all_end = np.take_along_axis(cum_all, last, axis=1)
        neg_before = np.take_along_axis(np.pad(cum_neg, ((0, 0), (1, 0))), first, axis=1)
        neg_after = cum_neg[:, -1:] - (neg_before + all_end - pos_end) / 2
        ap = (true_pos * pos_end / np.maximum(all_end, 1)).sum(axis=1) / cum_pos[:, -1]
        auc = (true_pos * neg_after).sum(axis=1) / (cum_pos[:, -1] * cum_neg[:, -1])
        return np.stack((ap, auc)).reshape(2, -1, len(methods)).mean(axis=1)

    observed = measure(np.ones(len(labels), dtype=np.int16))
    rng = np.random.default_rng(65112)
    cases = np.unique(ids)
    strata = [cases[labels[cases] == value] for value in (False, True)]
    distribution = []
    for _ in range(draws):
        weights = np.zeros(len(labels), dtype=np.int16)
        for pool in strata:
            weights[pool] = np.bincount(rng.integers(len(pool), size=len(pool)), minlength=len(pool))
        values = measure(weights)
        distribution.append(values - values[:, :1])
    interval = np.quantile(distribution, [0.025, 0.975], axis=0)
    return pd.DataFrame([
        {'metric': metric, 'method': method, 'delta': observed[i, j] - observed[i, 0],
         'lower95': interval[0, i, j], 'upper95': interval[1, i, j]}
        for i, metric in enumerate(('ap', 'roc_auc')) for j, method in enumerate(methods)
    ])
