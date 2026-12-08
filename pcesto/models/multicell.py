# -*- coding: utf-8 -*-
"""Cell-Conditioned Pairwise Comparison Model.

Building on the single-cell PCM, the cell type is injected into the score head
through an embedding:
    s(x, cell) = score_head([h(x); e_cell])
The same sequence therefore receives different scalar scores in different
cellular contexts, and the pairwise probability becomes
    P(A better than B | cell) = sigmoid(s(A, cell) - s(B, cell))
The encoder is frozen in the second stage, so only the cell embedding and the
score head are trained.
"""
import torch
import torch.nn as nn

from ..config import CELL_TYPES, CELL_EMB_DIM
from ..encoder import SharedEncoder


class CellConditionedPCM(nn.Module):
    """Cell-conditioned PCM: frozen shared encoder, cell embedding, score head."""

    def __init__(self, encoder=None, n_cells=len(CELL_TYPES),
                 cell_emb_dim=CELL_EMB_DIM, feature_dim=720,
                 freeze_encoder=True):
        super().__init__()
        self.encoder = encoder or SharedEncoder()
        self.feature_dim = feature_dim

        if freeze_encoder:
            for p in self.encoder.parameters():
                p.requires_grad = False

        self.cell_embedding = nn.Embedding(n_cells, cell_emb_dim)
        nn.init.normal_(self.cell_embedding.weight, mean=0.0, std=0.01)

        score_dim = feature_dim + cell_emb_dim      # 720 + 32 = 752
        self.score_head = nn.Sequential(
            nn.Linear(score_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 1),
        )
        self._init_score_head()

    def _init_score_head(self):
        for m in self.score_head:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def score(self, x, cell_id):
        """Scalar score s(x, cell) of a sequence in the given cell type."""
        h = self.encoder(x)
        e = self.cell_embedding(cell_id)
        return self.score_head(torch.cat([h, e], dim=1))

    def forward(self, x_a, x_b, cell_id):
        """Return the logit s(A, cell) - s(B, cell)."""
        return self.score(x_a, cell_id) - self.score(x_b, cell_id)

    def predict_prob(self, x_a, x_b, cell_id):
        """Return P(A better than B | cell)."""
        return torch.sigmoid(self.forward(x_a, x_b, cell_id))
