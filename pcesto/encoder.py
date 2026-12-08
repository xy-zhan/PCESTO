# -*- coding: utf-8 -*-
"""Shared sequence encoder: three 1-D convolutions plus a single Transformer
layer, producing a 720-dimensional feature vector."""
import torch
import torch.nn as nn

from .layers import PositionalEncoding


class SharedEncoder(nn.Module):
    """CNN + Transformer sequence encoder.

    The convolutional stack downsamples a 50 nt sequence to 6 time steps,
    which are then encoded by a Transformer and flattened into a
    6 x 120 = 720-dimensional feature vector. The PCM, MLC and regression
    models share this encoder.
    """

    def __init__(self, dropout=0.1):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv1d(4, 120, kernel_size=7, padding=3),
            nn.ReLU(), nn.MaxPool1d(2), nn.Dropout(0.2),      # 50 -> 25

            nn.Conv1d(120, 240, kernel_size=5, padding=2),
            nn.ReLU(), nn.MaxPool1d(2), nn.Dropout(0.2),      # 25 -> 12

            nn.Conv1d(240, 120, kernel_size=3, padding=1),
            nn.ReLU(), nn.MaxPool1d(2),                        # 12 -> 6
        )
        self.d_model = 120
        self.pos_encoder = PositionalEncoding(self.d_model, dropout=dropout)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model, nhead=4, dim_feedforward=256,
            dropout=dropout, batch_first=True, activation="relu")
        self.transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=1)

    def forward(self, x):
        x = self.cnn(x.permute(0, 2, 1))          # (B, 120, 6)
        x = x.permute(0, 2, 1)                    # (B, 6, 120)
        x_t = self.pos_encoder(x.permute(1, 0, 2))
        x = x_t.permute(1, 0, 2)
        return self.transformer(x).flatten(1)     # (B, 720)
