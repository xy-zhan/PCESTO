# -*- coding: utf-8 -*-
"""Pairwise Comparison Model (PCM).

A Siamese, weight-shared structure with a single scalar score head: both
sequences are mapped by the shared encoder and the score head to s(A) and s(B),
and the comparison probability is the sigmoid of their difference:
    P(A better than B) = sigmoid(s(A) - s(B))
The sigmoid of a score difference satisfies P(A>B) + P(B>A) = 1 and ranks all
sequences by one scalar, so the comparison is consistent and cyclic preferences
cannot occur.
"""
import torch
import torch.nn as nn

from ..encoder import SharedEncoder


class PairwiseComparisonModel(nn.Module):
    """Single-cell PCM: shared CNN-Transformer encoder plus a score head."""

    def __init__(self, encoder=None, feature_dim=720):
        super().__init__()
        self.encoder = encoder or SharedEncoder()
        self.score_head = nn.Sequential(
            nn.Linear(feature_dim, 256), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(256, 1),
        )

    def score(self, x):
        """Scalar score s(x) for a single sequence."""
        return self.score_head(self.encoder(x))

    def forward(self, x_a, x_b):
        """Return the logit s(A) - s(B)."""
        return self.score(x_a) - self.score(x_b)

    def predict_prob(self, x_a, x_b):
        """Return P(A better than B)."""
        return torch.sigmoid(self.forward(x_a, x_b))
