"""Mixed-type view encodings and normal-reference distance profiles."""

import numpy as np
import torch
from scipy.spatial.distance import cdist
from sklearn.cluster import MiniBatchKMeans
from sklearn.covariance import LedoitWolf
from sklearn.preprocessing import QuantileTransformer

from .perturbations import RECIPES, synthetic_rows
from .protocol import load_split, normal_partitions, typed_schema

VIEWS = ('raw', 'standard', 'minmax', 'quantile')
K = 20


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


def top_distances(query, reference, k=K, with_indices=False, exclude_self=False):
    ref_squared = np.einsum('ij,ij->i', reference, reference)
    chunks, indices = [], []
    for start in range(0, len(query), 256):
        batch = query[start:start+256]
        squared = -2 * (batch @ reference.T)
        squared += np.einsum('ij,ij->i', batch, batch)[:, None]
        squared += ref_squared
        np.maximum(squared, 0, out=squared)
        if exclude_self:
            rows = np.arange(len(batch))
            squared[rows, start + rows] = np.inf
        if with_indices:
            nearest = np.argpartition(squared, k - 1, axis=1)[:, :k]
            subset = np.take_along_axis(squared, nearest, axis=1)
            order = np.argsort(subset, axis=1)
            indices.append(np.take_along_axis(nearest, order, axis=1))
            chunks.append(np.sqrt(np.take_along_axis(subset, order, axis=1)))
        else:
            squared.partition(k - 1, axis=1)
            chunks.append(np.sqrt(np.sort(squared[:, :k], axis=1)))
    distance = np.concatenate(chunks)
    return (distance, np.concatenate(indices)) if with_indices else distance


def prepare_split(split, diagnose=False, ablate=False, extended=False, include_covariance=False):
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
    altered, altered_audit, _ = synthetic_rows(codes[fit], grids, fit_clusters, normal_rows, 243 + split)
    noisy, noise_audit, _ = synthetic_rows(codes[fit], grids, fit_clusters, normal_rows, 343 + split, noise_only=True)
    monitor_known = normal_rows | set(map(tuple, codes[monitor]))
    monitor_alt, monitor_audit, monitor_recipe = synthetic_rows(codes[monitor], grids, monitor_clusters, monitor_known, 443 + split)
    datasets = {'fit': {view: x[fit] for view, x in space.items()},
                'monitor': {view: x[monitor] for view, x in space.items()},
                'mixed': view_matrices(altered, fit_codes, grids, schema),
                'noise': view_matrices(noisy, fit_codes, grids, schema),
                'monitor_alt': view_matrices(monitor_alt, fit_codes, grids, schema),
                'pool': {view: x[partitions['pool']] for view, x in space.items()}}
    audit = {'schema': schema, 'reference_rows': len(reference), 'fit_queries': len(fit),
             'monitor_queries': len(monitor), 'fit_mixed': altered_audit, 'fit_noise': noise_audit,
             'monitor_mixed': monitor_audit}
    if diagnose or ablate or extended:
        mild, mild_audit, mild_assignments = synthetic_rows(
            codes[fit], grids, fit_clusters, normal_rows, 643 + split, mild=True)
        mild_monitor, mild_monitor_audit, mild_recipe = synthetic_rows(
            codes[monitor], grids, monitor_clusters, monitor_known, 743 + split, mild=True)
        datasets['mild'] = view_matrices(mild, fit_codes, grids, schema)
        datasets['monitor_mild'] = view_matrices(mild_monitor, fit_codes, grids, schema)
        audit.update(fit_mild=mild_audit, monitor_mild=mild_monitor_audit)
    else:
        mild_recipe = None

    if ablate:
        source = codes[fit]
        if extended:
            strong, strength_audit, strong_assignments = synthetic_rows(
                source, grids, fit_clusters, normal_rows, 643 + split)
            np.testing.assert_array_equal(mild_assignments, strong_assignments)
            datasets['matched_strong'] = view_matrices(strong, fit_codes, grids, schema)
            audit['fit_matched_strong'] = strength_audit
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

    profiles = {group: [] for group in datasets}
    scales = {}
    extra = {group: [] for group in datasets}
    for view in VIEWS:
        refs = space[view][reference]
        if extended:
            neighbors = {group: top_distances(matrices[view], refs, k=80, with_indices=True)
                         for group, matrices in datasets.items()}
            ref_radius = top_distances(refs, refs, exclude_self=True).mean(1)
            features = {group: np.column_stack([d[:, :k].mean(1) for k in (5, 40, 80)] +
                                               [d[:, :K].mean(1) / np.maximum(ref_radius[ids[:, :K]].mean(1), 1e-6)])
                        for group, (d, ids) in neighbors.items()}
            extra_scale = QuantileTransformer(n_quantiles=1000, output_distribution='uniform', subsample=None)
            extra_scale.fit(features['fit'])
            for group, matrix in features.items():
                extra[group].append(extra_scale.transform(matrix))
            raw = {group: d[:, :K] for group, (d, _) in neighbors.items()}
        else:
            raw = {group: top_distances(matrices[view], refs) for group, matrices in datasets.items()}
        direct = np.sort(cdist(datasets['fit'][view][:12], refs), axis=1)[:, :K]
        np.testing.assert_allclose(raw['fit'][:12], direct, atol=0.003, rtol=5e-4)
        scaler = QuantileTransformer(n_quantiles=1000, output_distribution='uniform', subsample=None)
        scaler.fit(raw['fit'].reshape(-1, 1))
        scales[view] = scaler.quantiles_.ravel()
        for group, values in raw.items():
            profiles[group].append(scaler.transform(values.reshape(-1, 1)).reshape(values.shape))
    profiles = {name: torch.from_numpy(np.stack(views, axis=1)) for name, views in profiles.items()}
    if extended:
        profiles['extra_distances'] = {name: torch.from_numpy(np.stack(views, axis=1)) for name, views in extra.items()}
    if include_covariance:
        # Partial whitening discounts redundant directions without fully amplifying rare categories.
        fit_matrix = space['minmax'][schema_ids]
        covariance = LedoitWolf().fit(fit_matrix)
        eigenvalues, eigenvectors = np.linalg.eigh(covariance.covariance_)
        projection = (eigenvectors * np.maximum(eigenvalues, 1e-8)**(-0.25)).astype(np.float32)
        white_ref = space['minmax'][reference] @ projection
        radii = {group: top_distances(matrices['minmax'] @ projection, white_ref, k=40).mean(1)
                 for group, matrices in datasets.items()}
        quantiles = QuantileTransformer(n_quantiles=1000, output_distribution='uniform', subsample=None)
        quantiles.fit(radii['fit'].reshape(-1, 1))
        profiles['covariance_distances'] = {group: torch.from_numpy(quantiles.transform(d[:, None]).ravel())
                                            for group, d in radii.items()}
    return partitions['pool'] + 1, profiles, scales, audit, {'monitor_alt': monitor_recipe, 'monitor_mild': mild_recipe}
