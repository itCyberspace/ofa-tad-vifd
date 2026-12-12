"""Attention pooling and sample-dependent fusion for the OFA view experts."""

import torch
from torch import nn

from .profiles import K, VIEWS

WIDTH = 16


class ViewExpert(nn.Module):
    def __init__(self, attention):
        super().__init__()
        self.encode = nn.Sequential(nn.Linear(1, WIDTH), nn.LayerNorm(WIDTH), nn.GELU())
        self.position = nn.Parameter(torch.randn(K, WIDTH) * 0.01)
        self.attention = nn.Sequential(nn.Linear(WIDTH, WIDTH), nn.Tanh(), nn.Linear(WIDTH, 1)) if attention else None
        self.score = nn.Sequential(nn.Linear(WIDTH, WIDTH), nn.GELU(), nn.Linear(WIDTH, 1))

    def forward(self, view, use_position=True):
        token = self.encode(view.unsqueeze(-1))
        if use_position:
            token = token + self.position
        if self.attention is None:
            embedding = token.mean(dim=1)
        else:
            weight = self.attention(token).softmax(dim=1)
            embedding = (weight * token).sum(dim=1)
        return embedding, self.score(embedding).squeeze(-1)


class ViewMixture(nn.Module):
    def __init__(self, views, gate, attention, use_position=True):
        super().__init__()
        self.indices = tuple(VIEWS.index(view) for view in views)
        self.use_position = use_position
        self.experts = nn.ModuleList(ViewExpert(attention) for _ in views)
        self.gate = nn.Sequential(nn.Linear(len(views) * WIDTH, WIDTH), nn.GELU(),
                                  nn.Linear(WIDTH, len(views))) if gate else None

    def components(self, profile):
        vectors, scores = zip(*(expert(profile[:, i], self.use_position)
                                for i, expert in zip(self.indices, self.experts, strict=True)))
        scores = torch.stack(scores, dim=1)
        if self.gate is None:
            return scores, None
        return scores, self.gate(torch.cat(vectors, dim=1))

    def forward(self, profile):
        scores, gate_logits = self.components(profile)
        weight = (torch.full_like(scores, 1 / len(self.indices)) if gate_logits is None else
                  (gate_logits / 0.4).softmax(dim=1))
        return (scores * weight).sum(dim=1).sigmoid(), weight


@torch.inference_mode()
def predict(model, profiles):
    model.eval()
    scores, weights = zip(*(model(batch) for batch in profiles.split(512)))
    return torch.cat(scores).numpy(), torch.cat(weights).numpy()
