"""VIFD data preparation and the frozen AnoLLM test protocol for OFA-TAD."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from .paths import DATA_CSV

SOURCE = Path(os.environ.get('VIFD_CSV', DATA_CSV))
CSV_SHA256 = 'a9ff2d9b5f2d7beb2d0bc99d7a74010a0a765147c0234cb0d8d0403bf6ace2d6'
UPSTREAM = 'https://github.com/amazon-science/AnoLLM-large-language-models-for-tabular-anomaly-detection'
COMMIT = 'a051ba450743ea5a57175be305212464fb7bdc16'
SPLIT_CODE = f'{UPSTREAM}/blob/{COMMIT}/src/data_utils.py#L493-L547'
METRIC_CODE = f'{UPSTREAM}/blob/{COMMIT}/src/get_results.py#L60-L76'
PAPER_LINK = 'https://proceedings.iclr.cc/paper_files/paper/2025/file/165bbd0a0a1b9470ec34d5afec582d2e-Paper-Conference.pdf'
PAPER = {'ap': 0.141, 'roc_auc': 0.569, 'f1': 0.162}
SEED_OFFSETS = (0, 1000, 2000)
MEASURES = ('ap', 'roc_auc', 'precision', 'recall', 'f1', 'accuracy', 'caught')
INTAKE = (
    'Month', 'WeekOfMonth', 'DayOfWeek', 'Make', 'AccidentArea',
    'DayOfWeekClaimed', 'MonthClaimed', 'WeekOfMonthClaimed', 'VehiclePrice',
    'Days:Policy-Accident', 'Days:Policy-Claim', 'PastNumberOfClaims',
    'AgeOfVehicle', 'AgeOfPolicyHolder', 'AgentType', 'NumberOfCars',
)
ORDER = {
    'AgeOfVehicle': ('new', '2 years', '3 years', '4 years', '5 years', '6 years', '7 years', 'more than 7'),
    'AgeOfPolicyHolder': ('16 to 17', '18 to 20', '21 to 25', '26 to 30', '31 to 35',
                         '36 to 40', '41 to 50', '51 to 65', 'over 65'),
    'VehiclePrice': ('less than 20,000', '20,000 to 29,000', '30,000 to 39,000',
                     '40,000 to 59,000', '60,000 to 69,000', 'more than 69,000'),
    'Days:Policy-Accident': ('1 to 7', '8 to 15', '15 to 30', 'more than 30'),
    'Days:Policy-Claim': ('1 to 7', '8 to 15', '15 to 30', 'more than 30'),
    'PastNumberOfClaims': ('none', '1', '2 to 4', 'more than 4'),
    'NumberOfCars': ('1 vehicle', '2 vehicles', '3 to 4', '5 to 8', 'more than 8'),
}


def official_splits(labels):
    """Reproduce the published five-split generator, including final row permutations."""
    rng = np.random.RandomState(42)
    normal = np.flatnonzero(labels == 0)
    fraud = np.flatnonzero(labels == 1)
    cutoff = len(normal) // 2
    for _ in range(5):
        order = rng.permutation(normal)
        yield rng.permutation(order[:cutoff]), rng.permutation(np.r_[order[cutoff:], fraud])


def load_split(index):
    if not SOURCE.is_file():
        raise FileNotFoundError(f'Place the official carclaims.csv at {SOURCE} or set VIFD_CSV.')
    digest = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    if digest != CSV_SHA256:
        raise ValueError('carclaims.csv does not match the official input byte checksum.')
    raw = pd.read_csv(SOURCE)
    labels = raw.FraudFound.eq('Yes').to_numpy()
    train, test = list(official_splits(labels))[index]
    assert (len(raw), len(train), len(test), int(labels[test].sum())) == (15420, 7248, 8172, 923)
    assert not labels[train].any() and not np.intersect1d(train, test).size
    return raw.loc[:, INTAKE], labels, {'train': train, 'test': test, 'pool': np.sort(test)}


def normal_partitions(train, split):
    """Return the reference, fit query and monitor rows in their original experiment order."""
    normal = np.random.default_rng(42 + split).permutation(train)
    cut = int(0.60 * len(normal))
    query = normal[cut:]
    monitor = int(0.15 * len(query))
    return normal[:cut], query[monitor:], query[:monitor]


def typed_schema(frame, train):
    targets, schema = [], {}
    for name, series in frame.items():
        if pd.api.types.is_numeric_dtype(series):
            data = series.to_numpy(float)
            reference = data[train]
            reference = np.sort(reference[np.isfinite(reference)])
            distinct = np.unique(reference)
            edges = (distinct[:-1] + distinct[1:]) / 2 if len(distinct) <= 10 else np.unique(
                np.quantile(reference, np.arange(1, 10) / 10, method='inverted_cdf'))
            edges = edges[edges < reference[-1]]
            bucket = np.searchsorted(edges, data)
            bucket[~np.isfinite(data)] = -1
            size = len(edges) + 1
            info = {'classes': size, 'ordered': size, 'type': 'numeric', 'edges': edges.tolist(),
                    'mean': float(reference.mean()), 'std': float(max(reference.std(), 1e-8)),
                    'range_1_99': np.quantile(reference, [0.01, 0.99]).tolist()}
        else:
            strings = series.astype('string')
            observed = set(strings.iloc[train].dropna())
            ordered = [value for value in ORDER.get(name, ()) if value in observed]
            vocabulary = ordered + sorted(observed - set(ordered))
            bucket = strings.map({value: j for j, value in enumerate(vocabulary)}).fillna(-1).to_numpy(int)
            info = {'classes': len(vocabulary), 'ordered': len(ordered), 'vocabulary': vocabulary,
                    'type': 'ordinal' if ordered else 'category'}
        if info['classes'] < 2:
            raise ValueError(f'Expected a varying field: {name}')
        schema[name] = info
        targets.append(bucket)
    return np.column_stack(targets), schema


def at_quota(truth, ranks, k):
    predicted = ranks <= k
    hit, positives = int(truth[predicted].sum()), int(truth.sum())
    false_pos, false_neg = k - hit, positives - hit
    result = {'caught': hit, 'false_positives': false_pos, 'false_negatives': false_neg,
              'true_negatives': len(truth) - positives - false_pos,
              'precision': hit / k if k else 0, 'recall': hit / positives,
              'f1': 2 * hit / (k + positives), 'accuracy': 1 - (false_pos + false_neg) / len(truth)}
    np.testing.assert_allclose(
        [result[name] for name in ('precision', 'recall', 'f1', 'accuracy')],
        [precision_score(truth, predicted, zero_division=0), recall_score(truth, predicted),
         f1_score(truth, predicted), accuracy_score(truth, predicted)],
    )
    return result


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)
