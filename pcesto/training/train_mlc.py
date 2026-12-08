# -*- coding: utf-8 -*-
"""MLC training.

Loads the stage-1 encoder, attaches the three-class head and trains for 25
epochs with a label-smoothed cross-entropy loss (smoothing 0.1) using AdamW,
batch size 128, weight decay 1e-5 and gradient clipping at 1.0. Class labels
come from tertile thresholds of the standardised training MRL. The best
checkpoint is selected by validation accuracy. The MLC is used only for
candidate pre-filtering in the beam search.
"""
import os

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.preprocessing import StandardScaler

from ..config import RANDOM_SEED
from ..encoding import encode_sequences
from ..models.mlc import MultiLevelClassifier
from . import common
from .datasets import (
    ClassDataset, compute_thresholds, mrl_to_labels,
)


def train_mlc(csv_path, out_path, encoder_ckpt=None, n_classes=3,
              epochs=25, batch_size=128, lr=1e-4, weight_decay=1e-5,
              label_smoothing=0.1, seed=RANDOM_SEED):
    device = common.get_device()
    common.set_seed(seed)

    df = common.load_utrr_csv(csv_path)
    train_df, val_df, _ = common.split_80_10_10(df, seed)

    scaler = StandardScaler()
    train_mrl = scaler.fit_transform(train_df[["MRL"]]).flatten()
    val_mrl = scaler.transform(val_df[["MRL"]]).flatten()

    thresholds = compute_thresholds(train_mrl, n_classes)
    train_labels = mrl_to_labels(train_mrl, thresholds)
    val_labels = mrl_to_labels(val_mrl, thresholds)

    x_train = encode_sequences(train_df["sequence"].tolist())
    x_val = encode_sequences(val_df["sequence"].tolist())
    train_loader = DataLoader(
        ClassDataset(x_train, train_labels),
        batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(
        ClassDataset(x_val, val_labels), batch_size=batch_size)

    model = MultiLevelClassifier(n_classes=n_classes).to(device)
    if encoder_ckpt and os.path.exists(encoder_ckpt):
        model.encoder.load_state_dict(
            torch.load(encoder_ckpt, map_location=device,
                       weights_only=True), strict=False)
        print(f"[mlc] loaded stage-1 encoder -> {encoder_ckpt}")

    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, "min", patience=3, factor=0.5)

    best_acc, best_state = 0.0, None
    for epoch in range(epochs):
        tl = common.classification_train_epoch(
            model, train_loader, optimizer, criterion, device)
        vl, va = common.classification_evaluate(
            model, val_loader, criterion, device)
        scheduler.step(vl)
        marker = ""
        if va > best_acc:
            best_acc = va
            best_state = {k: v.cpu().clone()
                          for k, v in model.state_dict().items()}
            marker = " *"
        print(f"[mlc] epoch {epoch + 1:2d} train={tl:.4f} val_loss={vl:.4f} "
              f"val_acc={va:.4f}{marker}", flush=True)

    common.ensure_parent_dir(out_path)
    torch.save(best_state, out_path)
    print(f"[mlc] saved -> {out_path}  best val_acc={best_acc:.4f}")
    return out_path
