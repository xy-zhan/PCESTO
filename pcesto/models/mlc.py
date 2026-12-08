# -*- coding: utf-8 -*-
"""Multi-Level Classifier (MLC).

A lightweight classification head on top of the shared encoder outputs logits
for three translation-efficiency classes (low / medium / high). Within the
beam search the MLC is used only for candidate pre-filtering: candidates are
kept in descending order of the softmax probability of the high class
(class 3, index 2). This lowers the number of candidates scored by the PCM by
roughly an order of magnitude while leaving the optimized sequences essentially
unchanged (w/o MLC ablation in the paper).
"""
import torch
import torch.nn as nn

from ..encoder import SharedEncoder


class MultiLevelClassifier(nn.Module):
    """Three-class classifier: shared encoder plus a 720->128->3 head."""

    def __init__(self, encoder=None, n_classes=3, feature_dim=720):
        super().__init__()
        self.encoder = encoder or SharedEncoder()
        self.n_classes = n_classes
        self.classifier = nn.Sequential(
            nn.Linear(feature_dim, 128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, n_classes),
        )

    def forward(self, x):
        return self.classifier(self.encoder(x))

    def predict_class(self, x):
        return torch.argmax(self.forward(x), dim=1)

    def predict_proba(self, x):
        return torch.softmax(self.forward(x), dim=1)
