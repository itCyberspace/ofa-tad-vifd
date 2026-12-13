"""Distance anchors and the trainable OFA-TAD residual mixture."""

import copy

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from .experts import ViewMixture
from .profiles import VIEWS

EPOCHS = 30
ENTROPY = 0.01


class AnchoredMixture(ViewMixture):
    def __init__(self, cap, shape=False, views=VIEWS, use_gate=True, use_attention=True,
                 use_position=True, use_anchor=True, profile_context=False):
        super().__init__(views, gate=use_gate, attention=use_attention, use_position=use_position,
                         profile_context=profile_context)
        self.cap = cap
        self.shape = shape
        self.use_anchor = use_anchor
        for expert in self.experts:
            torch.nn.init.zeros_(expert.score[-1].weight)
            torch.nn.init.zeros_(expert.score[-1].bias)

    def forward(self, profiles, anchor):
        if self.shape:
            profiles = 4 * (profiles - profiles.mean(dim=2, keepdim=True))
        evidence, gates = self.components(profiles)
        weights = (torch.full_like(evidence, 1 / len(self.indices)) if gates is None else
                   gates.softmax(dim=1))
        mixed = (evidence * weights).sum(1)
        correction = mixed if self.cap is None else self.cap * mixed.tanh()
        if self.use_anchor:
            correction = 4 * (anchor - 0.5) + correction
        return correction, weights


@torch.inference_mode()
def score(net, profiles, anchor):
    net.eval()
    out = [net(x, a)[0] for x, a in zip(profiles.split(512), anchor.split(512), strict=True)]
    return torch.cat(out).numpy()


def train(profiles, anchor, cap, seed, shape=True, recipe='mild', **options):
    torch.manual_seed(seed)
    net = AnchoredMixture(cap, shape, **options)
    optimizer = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.01)
    clean, fake = profiles['fit'], profiles[recipe]
    monitor_groups = ('monitor', 'monitor_alt', 'monitor_mild')
    monitor_x = torch.cat([profiles[g] for g in monitor_groups])
    monitor_a = torch.cat([anchor[g] for g in monitor_groups])
    count = len(profiles['monitor'])
    monitor_y = np.r_[np.zeros(count), np.ones(count)]
    labels = torch.arange(2 * len(clean)).ge(len(clean)).float()
    train_x, train_a = torch.cat((clean, fake)), torch.cat((anchor['fit'], anchor[recipe]))
    best, checkpoint, selected, history = -np.inf, None, None, []
    for epoch in range(1, EPOCHS + 1):
        net.train()
        for indices in torch.randperm(len(clean)).split(128):
            batch = torch.cat((indices, indices + len(clean)))
            logits, weights = net(train_x[batch], train_a[batch])
            loss = (logits.sigmoid() - labels[batch]).square().mean()
            if net.gate is not None:
                count_views = len(net.indices)
                usage = weights.mean(0).clamp_min(1e-8)
                loss += ENTROPY * (usage * (count_views * usage).log()).sum()
                loss += 0.025 * (weights * (count_views * weights.clamp_min(1e-8)).log()).sum(1).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

        clean_monitor, mixed_monitor, mild_monitor = np.split(score(net, monitor_x, monitor_a), 3)
        row = {'epoch': epoch}
        for label, pseudo in [('mixed', mixed_monitor), ('mild', mild_monitor)]:
            predictions = np.r_[clean_monitor, pseudo]
            row[f'{label}_ap'] = average_precision_score(monitor_y, predictions)
            row[f'{label}_auc'] = roc_auc_score(monitor_y, predictions)
        criterion = np.mean([value for key, value in row.items() if key != 'epoch'])
        row['criterion'] = float(criterion)
        history.append(row)
        if criterion > best:
            best, selected, checkpoint = criterion, row, copy.deepcopy(net.state_dict())
    net.load_state_dict(checkpoint)
    return net, selected, history
