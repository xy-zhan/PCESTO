# -*- coding: utf-8 -*-
"""MRL regression model (scorer for the w/o PCM ablation arm).

A regression head on top of the shared encoder predicts absolute MRL directly;
the architecture matches the regression model of the first training stage. In
the ablation this model replaces the PCM as the source of the optimization
direction: the predicted MRL is mapped to a 0-1 scale by an order-preserving
CDF over a fixed reference pool, after which the same constraint penalties and
beam logic as in the PCM search are reused.
"""
import torch
import torch.nn as nn

from ..encoder import SharedEncoder


class RegressionModel(nn.Module):
    """Shared encoder plus a 720->64->1 regression head."""

    def __init__(self, encoder=None):
        super().__init__()
        self.encoder = encoder or SharedEncoder()
        self.reg_head = nn.Sequential(
            nn.Linear(720, 64), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.reg_head(self.encoder(x))
