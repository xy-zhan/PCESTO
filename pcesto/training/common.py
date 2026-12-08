# -*- coding: utf-8 -*-
"""Shared training utilities: device, random seed, data loading and reusable
epoch loops."""
import os
from typing import Tuple

import numpy as np
import pandas as pd
import torch


def set_seed(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_utrr_csv(path: str, require_positive: bool = False) -> pd.DataFrame:
    """Read a preprocessed CSV with the two columns sequence and MRL."""
    df = pd.read_csv(path, usecols=["sequence", "MRL"])
    df = df.dropna(subset=["sequence", "MRL"])
    if require_positive:
        df = df[df["MRL"] > 0]
    return df.reset_index(drop=True)


def split_80_10_10(df: pd.DataFrame, seed: int = 42):
    """Split the sequences 80/10/10 (random_state=42, as in the original
    experiments)."""
    from sklearn.model_selection import train_test_split
    train_df, temp_df = train_test_split(
        df, test_size=0.2, random_state=seed)
    val_df, test_df = train_test_split(
        temp_df, test_size=0.5, random_state=seed)
    return train_df, val_df, test_df


def pairwise_train_epoch(model, loader, optimizer, device) -> float:
    """Train one epoch with the pairwise BCE loss (PCM)."""
    model.train()
    total = 0.0
    for x_a, x_b, label in loader:
        x_a = x_a.to(device)
        x_b = x_b.to(device)
        label = label.to(device).unsqueeze(1)
        optimizer.zero_grad()
        logit = model(x_a, x_b)
        loss = torch.nn.functional.binary_cross_entropy(
            torch.sigmoid(logit), label)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total += loss.item()
    return total / len(loader)


def pairwise_evaluate(model, loader, device) -> Tuple[float, float]:
    """Pairwise validation: returns (BCE loss, pairwise accuracy)."""
    model.eval()
    total, correct, count = 0.0, 0, 0
    with torch.no_grad():
        for x_a, x_b, label in loader:
            x_a = x_a.to(device)
            x_b = x_b.to(device)
            label = label.to(device)
            logit = model(x_a, x_b)
            prob = torch.sigmoid(logit).squeeze()
            total += torch.nn.functional.binary_cross_entropy(
                prob, label).item()
            pred = (logit > 0).squeeze()
            correct += (pred == label).sum().item()
            count += label.size(0)
    return total / len(loader), correct / count if count else 0.0


def classification_train_epoch(model, loader, optimizer, criterion,
                               device) -> float:
    """Train one epoch of classification (MLC)."""
    model.train()
    total = 0.0
    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        optimizer.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total += loss.item()
    return total / len(loader)


def classification_evaluate(model, loader, criterion, device):
    """Classification validation: returns (loss, accuracy)."""
    model.eval()
    total, correct, count = 0.0, 0, 0
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            logits = model(x)
            total += criterion(logits, y).item()
            pred = torch.argmax(logits, dim=1)
            correct += (pred == y).sum().item()
            count += y.size(0)
    return total / len(loader), correct / count if count else 0.0


def ensure_parent_dir(path: str) -> None:
    """Create the parent directory of path when it has one.

    A bare file name (no directory component) has nothing to create, which is
    the case the plain os.makedirs(os.path.dirname(...)) idiom breaks on.
    """
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
