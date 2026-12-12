"""Generate tabular pseudo-anomalies from normal training rows."""

import numpy as np

RECIPES = ('extrapolation', 'interpolation', 'noise', 'mask_fill')


def synthetic_rows(source, grids, clusters, known_normal, seed, noise_only=False, mild=False, assigned=None):
    rng = np.random.default_rng(seed)
    result = source.copy()
    sizes = np.array([len(grid) for grid in grids])
    ordered = (source >= 0) & (source < sizes)
    interior = (source > 0) & (source < sizes - 1)
    if assigned is not None:
        labels = np.asarray(assigned)
    elif noise_only:
        labels = np.full(len(source), RECIPES.index('noise'), dtype=int)
    else:
        # An endpoint can never change when pushed outwards and snapped to its legal grid.
        counts = np.bincount(np.arange(len(source)) % len(RECIPES))
        extrapolate = rng.choice(np.flatnonzero(interior.any(axis=1)), counts[0], replace=False)
        labels = np.zeros(len(source), dtype=int)
        others = np.setdiff1d(np.arange(len(source)), extrapolate)
        labels[others] = rng.permutation(np.repeat(np.arange(1, len(RECIPES)), counts[1:]))
    scales = np.array([grid[source[ordered[:, col], col]].std() if ordered[:, col].any() else 0
                       for col, grid in enumerate(grids)])
    cluster_donors = {label: np.flatnonzero(clusters != label) for label in np.unique(clusters)}
    legal_values = [set(column[column >= 0]) for column in source.T]
    min_edits, max_edits = (1, 3) if mild else (2, 5)
    for i in np.flatnonzero(labels >= 0):
        row, recipe = source[i], labels[i]
        for _ in range(100):
            candidate = row.copy()
            if recipe == 3:
                cols = rng.choice(np.flatnonzero(row >= 0), int(rng.integers(min_edits, max_edits)), replace=False)
                for col in cols:
                    donor = rng.choice(source[:, col])
                    if donor >= 0:
                        candidate[col] = donor
            else:
                donor = source[rng.choice(cluster_donors[clusters[i]])] if recipe == 1 else source[rng.integers(len(source))]
                if recipe == 2:
                    eligible = ordered[i]
                else:
                    eligible = ordered[i] & (donor >= 0) & (donor < sizes)
                    if recipe == 0:
                        eligible &= interior[i] & (donor != row)
                cols = np.flatnonzero(eligible)
                cols = rng.choice(cols, min(len(cols), int(rng.integers(min_edits, max_edits))), replace=False)
                alpha = rng.uniform(0.5, 1.5) if recipe == 0 else rng.uniform(0.35, 0.65)
                for col in cols:
                    grid = grids[col]
                    start = grid[row[col]]
                    if recipe == 2:
                        altered = start + rng.normal(0, max(scales[col], 0.65))
                    elif recipe == 0:
                        altered = start + alpha * (start - grid[donor[col]])
                    else:
                        altered = start + alpha * (grid[donor[col]] - start)
                    candidate[col] = np.argmin(np.abs(grid - altered))
                if recipe == 1:
                    # Sample up to one nominal category from the other cluster.
                    options = np.flatnonzero((sizes == 0) & (row >= 0) & (donor >= 0) & (row != donor))
                    if len(options):
                        col = rng.choice(options)
                        candidate[col] = donor[col]
            if tuple(candidate) not in known_normal and np.any(candidate != row):
                result[i] = candidate
                break
        else:
            raise RuntimeError(f'No admissible {RECIPES[recipe]} perturbation for query {i}')

    np.testing.assert_array_equal(result < 0, source < 0)
    for col, grid in enumerate(grids):
        assert set(result[:, col]) - {-1} <= legal_values[col] | set(range(len(grid)))
    changed = (result != source).sum(1)
    audit = {name: {'count': int((labels == i).sum()),
                    'mean_fields_changed': float(changed[labels == i].mean())}
             for i, name in enumerate(RECIPES) if (labels == i).any()}
    return result, audit, labels
