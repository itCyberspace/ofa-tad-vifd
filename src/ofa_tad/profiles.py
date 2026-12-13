"""Mixed-type view encodings and normal-reference distance profiles."""

import numpy as np
import torch
from scipy.spatial.distance import cdist
from sklearn.cluster import MiniBatchKMeans
from sklearn.preprocessing import QuantileTransformer

from .perturbations import RECIPES, synthetic_rows
from .protocol import load_split, normal_partitions, typed_schema

VIEWS = ('raw', 'standard', 'minmax', 'quantile')
K = 20
PROFILE_RANKS = (1, 2, 3, 4, 5, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32, 40, 50, 60, 70, 80)


def encode_fields(frame, buckets, schema, reference_ids):
    """Represent fields by training-vocabulary codes and store ordered value grids."""
    codes = buckets.copy()
    grids = []
    for col, (name, spec) in enumerate(schema.items()):
        if spec['type'] == 'numeric':
            original = frame[name].to_numpy(float)
            values = original[reference_ids]
            grid = np.unique(values[np.isfinite(values)])
            found = np.searchsorted(grid, original).clip(0, len(grid) - 1)
            codes[:, col] = np.where(original == grid[found], found, -1)
        else:
            grid = np.arange(spec['ordered'], dtype=float)
        grids.append(grid)
    return codes, grids


def view_matrices(codes, fit_codes, grids, schema):
    views = {name: [] for name in VIEWS}
    for col, (spec, grid) in enumerate(zip(schema.values(), grids, strict=True)):
        current = codes[:, col]
        if len(grid):
            ordered = (current >= 0) & (current < len(grid))
            fit = fit_codes[:, col]
            fit_values = np.sort(grid[fit[(fit >= 0) & (fit < len(grid))]])
            values = np.full(len(current), np.median(fit_values))
            values[ordered] = grid[current[ordered]]
            edges = (fit_values[0], fit_values[-1])
            middle_rank = (np.searchsorted(fit_values, values, 'left') +
                           np.searchsorted(fit_values, values, 'right')) / (2 * len(fit_values))
            transforms = (values, (values - fit_values.mean()) / max(fit_values.std(), 1e-8),
                          (values - edges[0]) / max(edges[1] - edges[0], 1e-8), middle_rank)
            # One-hot tags retain business values such as "none" without ordering them.
            token = np.where(ordered, 0, np.where(current < 0, 1, 2 + current - len(grid)))
            tags = (token[:, None] == np.arange(2 + max(0, spec['classes'] - len(grid)))) * 2**-0.5
            for view, transformed in zip(VIEWS, transforms, strict=True):
                views[view].extend((transformed[:, None], tags))
        else:
            tags = (current[:, None] == np.arange(-1, spec['classes'])) * 2**-0.5
            for view in VIEWS:
                views[view].append(tags)
    return {name: np.column_stack(parts).astype(np.float32) for name, parts in views.items()}


def top_distances(query, reference, k):
    ref_squared = np.einsum('ij,ij->i', reference, reference)
    chunks = []
    for start in range(0, len(query), 256):
        batch = query[start:start+256]
        squared = -2 * (batch @ reference.T)
        squared += np.einsum('ij,ij->i', batch, batch)[:, None]
        squared += ref_squared
        np.maximum(squared, 0, out=squared)
        nearest = np.argpartition(squared, k - 1, axis=1)[:, :k]
        subset = np.take_along_axis(squared, nearest, axis=1)
        chunks.append(np.sqrt(np.sort(subset, axis=1)))
    return np.concatenate(chunks)


def normal_quantile_features(features):
    scaler = QuantileTransformer(n_quantiles=1000, output_distribution='uniform', subsample=None)
    scaler.fit(features['fit'])
    return {group: scaler.transform(values) for group, values in features.items()}


def prepare_split(split, ablate=False, perturbation_draws=1):
    """Fit normal-only feature maps and return the anchor and expert inputs."""
    frame, _, partitions = load_split(split)
    train_ids = partitions['train']
    reference, fit, monitor = normal_partitions(train_ids, split)
    np.testing.assert_array_equal(np.sort(np.r_[reference, fit, monitor]), np.sort(train_ids))
    assert not np.intersect1d(train_ids, partitions['pool']).size
    schema_ids = np.r_[reference, fit]
    buckets, schema = typed_schema(frame, schema_ids)
    codes, grids = encode_fields(frame, buckets, schema, schema_ids)
    fit_codes = codes[schema_ids]
    normal_rows = set(map(tuple, fit_codes))
    space = view_matrices(codes, fit_codes, grids, schema)
    kmeans = MiniBatchKMeans(5, batch_size=256, n_init=3, random_state=141 + split)
    kmeans.fit(space['minmax'][fit])
    fit_clusters = kmeans.predict(space['minmax'][fit])
    monitor_clusters = kmeans.predict(space['minmax'][monitor])
    monitor_known = normal_rows | set(map(tuple, codes[monitor]))
    monitor_alt, monitor_audit, _ = synthetic_rows(
        codes[monitor], grids, monitor_clusters, monitor_known, 443 + split)
    mild, mild_audit, mild_assignments = synthetic_rows(
        codes[fit], grids, fit_clusters, normal_rows, 643 + split, mild=True)
    mild_monitor, mild_monitor_audit, monitor_assignments = synthetic_rows(
        codes[monitor], grids, monitor_clusters, monitor_known, 743 + split, mild=True)
    datasets = {
        'fit': {view: x[fit] for view, x in space.items()},
        'monitor': {view: x[monitor] for view, x in space.items()},
        'pool': {view: x[partitions['pool']] for view, x in space.items()},
        'monitor_alt': view_matrices(monitor_alt, fit_codes, grids, schema),
        'mild': view_matrices(mild, fit_codes, grids, schema),
        'monitor_mild': view_matrices(mild_monitor, fit_codes, grids, schema),
    }
    audit = {
        'schema': schema, 'reference_rows': len(reference), 'fit_queries': len(fit),
        'monitor_queries': len(monitor), 'fit_mild': mild_audit,
        'monitor_mixed': monitor_audit, 'monitor_mild': mild_monitor_audit,
    }
    if perturbation_draws > 1:
        groups = (
            ('mild', fit, fit_clusters, normal_rows, mild_assignments),
            ('monitor_mild', monitor, monitor_clusters, monitor_known, monitor_assignments),
        )
        for group, query, clusters, known, assignments in groups:
            for draw in range(1, perturbation_draws):
                seed = 10000 * (split + 1) + 2 * draw + int(group == 'monitor_mild')
                rows, _, _ = synthetic_rows(codes[query], grids, clusters, known, seed,
                                            mild=True, assigned=assignments)
                datasets[f'{group}_{draw}'] = view_matrices(rows, fit_codes, grids, schema)
    if ablate:
        source = codes[fit]
        sizes = np.array([len(grid) for grid in grids])
        can_extrapolate = ((source > 0) & (source < sizes - 1)).any(axis=1)
        audit['recipe_ablations'] = {}
        for drop, recipe in enumerate(RECIPES):
            removed = np.flatnonzero(mild_assignments == drop)
            remain = [i for i in range(len(RECIPES)) if i != drop]
            counts = np.bincount(np.arange(len(removed)) % len(remain))
            assigned = np.full(len(source), -1, dtype=int)
            rng = np.random.default_rng(843 + 10 * split + drop)
            if drop != 0:
                candidates = removed[can_extrapolate[removed]]
                extrapolate = rng.choice(candidates, counts[remain.index(0)], replace=False)
                assigned[extrapolate] = 0
                removed = np.setdiff1d(removed, extrapolate)
            assigned[removed] = rng.permutation(np.repeat([i for i in remain if i != 0],
                                                          [n for i, n in zip(remain, counts, strict=True) if i != 0]))
            new_rows, _, _ = synthetic_rows(source, grids, fit_clusters, normal_rows, 943 + 10 * split + drop,
                                           mild=True, assigned=assigned)
            changed = assigned >= 0
            np.testing.assert_array_equal(changed, mild_assignments == drop)
            combined = mild.copy()
            combined[changed] = new_rows[changed]
            new_recipe = np.where(changed, assigned, mild_assignments)
            assert drop not in new_recipe
            name = f'no_{recipe}'
            datasets[name] = view_matrices(combined, fit_codes, grids, schema)
            audit['recipe_ablations'][name] = {label: int((new_recipe == i).sum())
                                               for i, label in enumerate(RECIPES)}

    families = {'ranked_profiles': np.asarray(PROFILE_RANKS) - 1}
    if ablate:
        families['nearby_profiles'] = np.arange(K)
    anchors = {group: [] for group in datasets}
    sequences = {family: {group: [] for group in datasets} for family in families}
    for view in VIEWS:
        refs = space[view][reference]
        distances = {group: top_distances(matrices[view], refs, k=160)
                     for group, matrices in datasets.items()}
        direct = np.sort(cdist(datasets['fit'][view][:12], refs), axis=1)[:, :K]
        np.testing.assert_allclose(distances['fit'][:12, :K], direct, atol=0.003, rtol=5e-4)
        means = {group: np.column_stack((d[:, :80].mean(1), d.mean(1))) for group, d in distances.items()}
        for group, values in normal_quantile_features(means).items():
            anchors[group].append(values)
        for family, columns in families.items():
            selected = {group: d[:, columns] for group, d in distances.items()}
            for group, values in normal_quantile_features(selected).items():
                sequences[family][group].append(values)

    inputs = {'anchor_distances': anchors, **sequences}
    tensors = {name: {group: torch.from_numpy(np.stack(views, axis=1))
                      for group, views in groups.items()}
               for name, groups in inputs.items()}
    return partitions['pool'] + 1, tensors, audit
