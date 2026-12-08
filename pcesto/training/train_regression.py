# -*- coding: utf-8 -*-
"""MRL regression training.

Two use cases:
  - train_encoder: stage-1 regression pretraining; only the encoder weights are
    saved, as the initialisation basis for the PCM/MLC/multi-cell models;
  - train_full_regression: trains a complete regression model (encoder plus
    regression head) to score the w/o PCM ablation, saving the standardisation
    parameters and the fixed CDF reference pool as well.
Both use the same data split, standardisation and training protocol.
"""
import json

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.preprocessing import StandardScaler
from scipy.stats import pearsonr

from ..config import RANDOM_SEED
from ..encoding import encode_sequences
from ..models.regression import RegressionModel
from . import common


class _TensorDataset(torch.utils.data.Dataset):
    def __init__(self, x, y):
        self.x = torch.tensor(x, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return self.x[i], self.y[i]


def _prepare(csv_path, seed, device):
    df = common.load_utrr_csv(csv_path)
    train_df, val_df, _ = common.split_80_10_10(df, seed)
    scaler = StandardScaler()
    y_train = scaler.fit_transform(train_df[["MRL"]])
    y_val = scaler.transform(val_df[["MRL"]])
    x_train = encode_sequences(train_df["sequence"].tolist())
    x_val = encode_sequences(val_df["sequence"].tolist())
    train_loader = DataLoader(
        _TensorDataset(x_train, y_train), batch_size=128, shuffle=True)
    val_loader = DataLoader(
        _TensorDataset(x_val, y_val), batch_size=128)
    return train_df, train_loader, val_loader, scaler


def _fit(model, train_loader, val_loader, epochs, lr, weight_decay,
         device, log_prefix=""):
    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, "min", patience=4, factor=0.5)

    best_mse, best_state, best_r = float("inf"), None, 0.0
    for epoch in range(epochs):
        model.train()
        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        model.eval()
        preds, targets = [], []
        with torch.no_grad():
            for x, y in val_loader:
                x = x.to(device)
                preds.append(model(x).cpu().numpy())
                targets.append(y.numpy())
        preds = np.vstack(preds)
        targets = np.vstack(targets)
        val_mse = float(np.mean((preds - targets) ** 2))
        val_r = pearsonr(preds.flatten(), targets.flatten())[0]
        scheduler.step(val_mse)

        if val_mse < best_mse:
            best_mse = val_mse
            best_r = val_r
            best_state = {k: v.cpu().clone()
                          for k, v in model.state_dict().items()}
        print(f"{log_prefix}epoch {epoch + 1:2d} val_mse={val_mse:.4f} "
              f"val_r={val_r:.4f}", flush=True)

    model.load_state_dict(best_state)
    return model, best_state, best_mse, best_r

@torch.no_grad()


def _predict(model, x_np, device, batch=1024):
    out = []
    x = torch.tensor(x_np, dtype=torch.float32, device=device)
    for i in range(0, len(x), batch):
        out.append(model(x[i:i + batch]).squeeze(-1).cpu().numpy())
    return np.concatenate(out)


def train_encoder(csv_path, out_path, epochs=20, lr=1e-4,
                  weight_decay=1e-5, seed=RANDOM_SEED):
    """Stage 1: regression pretraining; saves the encoder weights only."""
    device = common.get_device()
    common.set_seed(seed)
    train_df, train_loader, val_loader, _ = _prepare(
        csv_path, seed, device)
    model = RegressionModel().to(device)
    model, _, best_mse, best_r = _fit(
        model, train_loader, val_loader, epochs, lr, weight_decay,
        device, log_prefix="[encoder] ")

    encoder_state = {k: v.cpu().clone()
                     for k, v in model.encoder.state_dict().items()}
    common.ensure_parent_dir(out_path)
    torch.save(encoder_state, out_path)
    print(f"[encoder] saved -> {out_path}  val_mse={best_mse:.4f} "
          f"val_r={best_r:.4f}")
    return out_path


def train_full_regression(csv_path, ckpt_path, cdf_path, scaler_path,
                          epochs=20, lr=1e-4, weight_decay=1e-5,
                          n_cdf_ref=10000, seed=RANDOM_SEED):
    """w/o PCM ablation: full regression model plus scaler and CDF reference."""
    device = common.get_device()
    common.set_seed(seed)
    train_df, train_loader, val_loader, scaler = _prepare(
        csv_path, seed, device)
    model = RegressionModel().to(device)
    model, best_state, _, _ = _fit(
        model, train_loader, val_loader, epochs, lr, weight_decay,
        device, log_prefix="[reg-full] ")

    common.ensure_parent_dir(ckpt_path)
    torch.save(best_state, ckpt_path)
    print(f"[reg-full] saved model -> {ckpt_path}")

    with open(scaler_path, "w", encoding="utf-8") as f:
        json.dump({"mean": float(scaler.mean_[0]),
                   "scale": float(scaler.scale_[0])}, f)
    print(f"[reg-full] saved scaler -> {scaler_path}")

    rng = np.random.RandomState(seed)
    idx = rng.choice(
        len(train_df), size=min(n_cdf_ref, len(train_df)), replace=False)
    ref_seqs = train_df["sequence"].iloc[idx].tolist()
    ref_pred = _predict(model, encode_sequences(ref_seqs), device)
    np.save(cdf_path, np.sort(ref_pred))
    print(f"[reg-full] saved cdf ref -> {cdf_path} n={len(ref_pred)}")
    return ckpt_path
