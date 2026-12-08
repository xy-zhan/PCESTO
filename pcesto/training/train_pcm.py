# -*- coding: utf-8 -*-
"""Single-cell PCM training (stage 2 of the pairwise comparison model).

Loads the stage-1 regression encoder, attaches the score head and trains with
the pairwise BCE loss for 30 epochs. The encoder is fine-tuned at a low learning
rate (1e-5) while the score head uses 1e-4; the learning rate is halved after 5
epochs without validation improvement, and in addition training stops early
after 8 such epochs. Pairs are built from the training split by MRL-difference
terciles in a 2:5:3 ratio (200k pairs); the best checkpoint is selected by
validation pairwise accuracy.
"""

import torch
from torch.utils.data import DataLoader
from sklearn.preprocessing import StandardScaler

from ..config import RANDOM_SEED
from ..encoding import encode_sequences
from ..models.pcm import PairwiseComparisonModel
from . import common
from .datasets import PairDataset


def train_pcm(csv_path, encoder_ckpt, out_path, epochs=30,
              batch_size=128, lr_encoder=1e-5, lr_head=1e-4,
              weight_decay=1e-5, n_pairs_train=200000,
              n_pairs_val=20000, early_stop=8, seed=RANDOM_SEED):
    device = common.get_device()
    common.set_seed(seed)

    df = common.load_utrr_csv(csv_path)
    train_df, val_df, _ = common.split_80_10_10(df, seed)

    scaler = StandardScaler()
    train_mrl = scaler.fit_transform(train_df[["MRL"]]).flatten()
    val_mrl = scaler.transform(val_df[["MRL"]]).flatten()

    x_train = encode_sequences(train_df["sequence"].tolist())
    x_val = encode_sequences(val_df["sequence"].tolist())

    train_loader = DataLoader(
        PairDataset(x_train, train_mrl, n_pairs=n_pairs_train,
                    margin=0.0, strategy="stratified", seed=seed),
        batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(
        PairDataset(x_val, val_mrl, n_pairs=n_pairs_val,
                    margin=0.0, strategy="random", seed=seed + 1),
        batch_size=batch_size)

    model = PairwiseComparisonModel().to(device)
    model.encoder.load_state_dict(
        torch.load(encoder_ckpt, map_location=device,
                   weights_only=True), strict=False)
    print(f"[pcm] loaded stage-1 encoder -> {encoder_ckpt}")

    optimizer = torch.optim.AdamW([
        {"params": model.encoder.parameters(), "lr": lr_encoder},
        {"params": model.score_head.parameters(), "lr": lr_head},
    ], weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, "min", patience=5, factor=0.5)

    best_acc, best_state, best_epoch = 0.0, None, -1
    for epoch in range(epochs):
        tl = common.pairwise_train_epoch(
            model, train_loader, optimizer, device)
        vl, va = common.pairwise_evaluate(model, val_loader, device)
        scheduler.step(vl)
        marker = ""
        if va > best_acc:
            best_acc = va
            best_epoch = epoch
            best_state = {k: v.cpu().clone()
                          for k, v in model.state_dict().items()}
            marker = " *"
        print(f"[pcm] epoch {epoch + 1:2d} train={tl:.4f} val_loss={vl:.4f} "
              f"val_acc={va:.4f}{marker}", flush=True)
        if epoch - best_epoch >= early_stop:
            print(f"[pcm] early stop at epoch {epoch + 1}")
            break

    common.ensure_parent_dir(out_path)
    torch.save(best_state, out_path)
    print(f"[pcm] saved -> {out_path}  best val_acc={best_acc:.4f}")
    return out_path
