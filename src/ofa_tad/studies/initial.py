"""Run the early OFA-TAD migration and its first comparison groups."""

import argparse
import copy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from ..experts import WIDTH, ViewMixture, predict
from ..model import ENTROPY, EPOCHS
from ..paths import INITIAL_RESULTS as OUTPUT
from ..perturbations import RECIPES
from ..profiles import K, VIEWS, prepare_split
from ..protocol import write_json


CONFIGS = {
    'ofa_full': (VIEWS, True, True, 'mixed'),
    'ofa_equal': (VIEWS, False, True, 'mixed'),
    'ofa_noise_only': (VIEWS, True, True, 'noise'),
    'ofa_mean_pool': (VIEWS, True, False, 'mixed'),
    'ofa_minmax_only': (('minmax',), False, True, 'mixed'),
}


def fit_model(train, altered, monitor, monitor_alt, config, seed):
    views, gate, attention, _ = config
    torch.manual_seed(seed)
    model = ViewMixture(views, gate, attention)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    training = torch.cat((train, altered))
    truth = torch.arange(len(training)).ge(len(train)).float()
    monitor_set = torch.cat((monitor, monitor_alt))
    monitor_y = np.r_[np.zeros(len(monitor)), np.ones(len(monitor_alt))]
    best, checkpoint = -np.inf, None
    history = []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        loss_total = 0.0
        for batch in torch.randperm(len(training)).split(256):
            score, weight = model(training[batch])
            loss = (score - truth[batch]).square().mean()
            if gate:
                usage = weight.mean(dim=0).clamp_min(1e-8)
                loss += ENTROPY * (usage * (usage * len(views)).log()).sum()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            loss_total += loss.item() * len(batch)
        monitor_scores, _ = predict(model, monitor_set)
        ap = average_precision_score(monitor_y, monitor_scores)
        auc = roc_auc_score(monitor_y, monitor_scores)
        history.append({'epoch': epoch, 'loss': loss_total / len(training), 'proxy_ap': ap, 'proxy_auc': auc})
        if (ap + auc) / 2 > best:
            best = (ap + auc) / 2
            checkpoint = copy.deepcopy(model.state_dict())
            selected = history[-1]
    model.load_state_dict(checkpoint)
    return model, history, selected


def run_split(split, out):
    slot = f'split_{split:02d}'
    ids, profiles, scales, audit, _ = prepare_split(split)
    print(f'{slot} prepared four views and audited synthetic rows', flush=True)

    merged = profiles['pool'].mean(dim=2).numpy()
    scores = {f'distance_{view}': merged[:, col] for col, view in enumerate(VIEWS)}
    scores['distance_equal'] = merged.mean(axis=1)
    weights, states, selected, history = {}, {}, {}, []
    for method, config in CONFIGS.items():
        model, log, best = fit_model(profiles['fit'], profiles[config[3]], profiles['monitor'],
                                     profiles['monitor_alt'], config, seed=543 + split)
        history.extend(dict(method=method, **row) for row in log)
        selected[method] = best
        scores[method], weights[method] = predict(model, profiles['pool'])
        np.testing.assert_allclose(weights[method].sum(axis=1), 1, atol=2e-6)
        states[method] = model.state_dict()
        print(f'{slot} {method} epoch {best["epoch"]} proxy AP {best["proxy_ap"]:.4f}', flush=True)

    out.mkdir(parents=True, exist_ok=True)
    write_json(out / 'training.json', {'views': VIEWS, 'neighbors': K, 'width': WIDTH, 'epochs': EPOCHS,
                                     'entropy_weight': ENTROPY, 'variants': CONFIGS,
                                     'seed': 543 + split, 'checkpoints': selected, **audit})
    pd.DataFrame(history).to_csv(out / 'training_curve.csv', index=False)
    torch.save(states, out / 'checkpoints.pt')
    np.savez_compressed(out / 'distance_quantiles.npz', **scales)
    np.savez_compressed(out / 'gate_weights.npz', row_number=ids, **weights)
    np.savez_compressed(out / 'scores.npz', row_number=ids, **scores)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', type=int, choices=range(5), required=True)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    run_split(args.split, args.output / f'split_{args.split:02d}')
