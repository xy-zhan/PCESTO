# -*- coding: utf-8 -*-
"""Training datasets: pairwise sampling, classification labels and multi-cell
pairing.

Definitions follow the original experiments:
  - PairDataset: samples sequence pairs online from (sequence, MRL), with
    random / stratified / hard strategies;
  - ClassDataset / compute_thresholds / mrl_to_labels: three-class label
    construction;
  - MultiCellPairDataset: joint pairing across three cell types, including
    flipped-pair augmentation.
"""
from typing import List, Dict, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from ..config import CELL_TYPES


# ------------------------------------------------------------------
# Pairwise dataset (single-cell PCM training)
# ------------------------------------------------------------------

class PairDataset(Dataset):
    """Pairwise training dataset: samples (seq_A, seq_B, label) online.

    label=1 when MRL_A > MRL_B, otherwise 0. MRL should be standardised
    beforehand.
    """

    def __init__(self, X: np.ndarray, y_mrl: np.ndarray,
                 n_pairs: int = 100000, margin: float = 0.0,
                 strategy: str = "stratified", seed: int = 42):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y_mrl = torch.tensor(y_mrl, dtype=torch.float32).flatten()
        self.N = len(self.X)
        self.n_pairs = n_pairs
        self.margin = margin
        self.strategy = strategy
        self.rng = np.random.RandomState(seed)

        self.sorted_indices = np.argsort(self.y_mrl.numpy())
        self.low_thresh = np.percentile(self.y_mrl.numpy(), 33.3)
        self.high_thresh = np.percentile(self.y_mrl.numpy(), 66.7)
        self._build_pairs()

    def _build_pairs(self):
        if self.strategy == "random":
            self.pairs = self._sample_random()
        elif self.strategy == "stratified":
            self.pairs = self._sample_stratified()
        elif self.strategy == "hard":
            self.pairs = self._sample_hard()
        else:
            raise ValueError(f"unknown sampling strategy: {self.strategy}")

    def _sample_random(self):
        pairs = []
        y = self.y_mrl.numpy()
        attempts = 0
        max_attempts = self.n_pairs * 10
        while len(pairs) < self.n_pairs and attempts < max_attempts:
            i, j = self.rng.randint(0, self.N, size=2)
            if i == j:
                attempts += 1
                continue
            diff = abs(float(y[i] - y[j]))
            if diff < self.margin:
                attempts += 1
                continue
            label = 1.0 if y[i] > y[j] else 0.0
            pairs.append((int(i), int(j), label))
            attempts += 1
        return pairs

    def _sample_stratified(self):
        y = self.y_mrl.numpy()
        n_easy = int(self.n_pairs * 0.2)
        n_medium = int(self.n_pairs * 0.5)
        n_hard = self.n_pairs - n_easy - n_medium

        threshold_range = self.high_thresh - self.low_thresh
        easy_margin = threshold_range
        medium_margin = threshold_range * 0.3

        pairs = []
        pairs += self._sample_with_margin(
            n_easy, min_margin=easy_margin, y=y)
        pairs += self._sample_with_margin(
            n_medium, min_margin=medium_margin,
            max_margin=easy_margin, y=y)
        pairs += self._sample_with_margin(
            n_hard, min_margin=self.margin,
            max_margin=medium_margin, y=y)
        self.rng.shuffle(pairs)
        return pairs

    def _sample_hard(self):
        y = self.y_mrl.numpy()
        mid_mask = (y >= self.low_thresh) & (y <= self.high_thresh)
        mid_indices = np.where(mid_mask)[0]
        pairs = []
        attempts = 0
        max_attempts = self.n_pairs * 20
        while len(pairs) < self.n_pairs and attempts < max_attempts:
            i = self.rng.choice(mid_indices) if len(mid_indices) > 0 \
                else self.rng.randint(0, self.N)
            j = self.rng.randint(0, self.N)
            if i == j:
                attempts += 1
                continue
            diff = abs(float(y[i] - y[j]))
            if diff < self.margin:
                attempts += 1
                continue
            label = 1.0 if y[i] > y[j] else 0.0
            pairs.append((int(i), int(j), label))
            attempts += 1
        return pairs

    def _sample_with_margin(self, n, min_margin,
                            max_margin=float("inf"), y=None):
        if y is None:
            y = self.y_mrl.numpy()
        pairs = []
        attempts = 0
        max_attempts = n * 20
        while len(pairs) < n and attempts < max_attempts:
            i, j = self.rng.randint(0, self.N, size=2)
            if i == j:
                attempts += 1
                continue
            diff = abs(float(y[i] - y[j]))
            if diff < min_margin or diff > max_margin:
                attempts += 1
                continue
            label = 1.0 if y[i] > y[j] else 0.0
            pairs.append((int(i), int(j), label))
            attempts += 1
        return pairs

    def resample(self):
        self._build_pairs()

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        i, j, label = self.pairs[idx]
        return self.X[i], self.X[j], torch.tensor(label, dtype=torch.float32)


# ------------------------------------------------------------------
# Classification dataset (MLC training)
# ------------------------------------------------------------------

class ClassDataset(Dataset):
    """Single-sequence classification dataset (X, y_class)."""

    def __init__(self, X: np.ndarray, y_class: np.ndarray):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y_class, dtype=torch.long)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def compute_thresholds(train_mrl, n_classes=3):
    """Tertile thresholds."""
    return [np.percentile(train_mrl, k * 100 / n_classes)
            for k in range(1, n_classes)]


def mrl_to_labels(mrl_values, thresholds):
    """Map standardised MRL to 0/1/2 class labels."""
    labels = np.zeros_like(mrl_values, dtype=np.int64)
    for i, thresh in enumerate(thresholds):
        labels[mrl_values >= thresh] = i + 1
    return labels


# ------------------------------------------------------------------
# Multi-cell pairwise dataset
# ------------------------------------------------------------------

class MultiCellPairDataset(Dataset):
    """Multi-cell pairwise dataset: (seq_A, seq_B, cell_id, label).

    mrl_dict maps cell_id to an MRL array, with missing values encoded as NaN.
    label=1 when MRL_A > MRL_B within the specified cell type.
    """

    def __init__(self, sequences: List[str],
                 mrl_dict: Dict[int, np.ndarray],
                 n_pairs: int = 150000, margin: float = 0.0,
                 flip_enhance: bool = True, seed: int = 42,
                 n_cells: int = len(CELL_TYPES)):
        from ..encoding import encode_sequences
        self.sequences = sequences
        self.mrl_dict = mrl_dict
        self.n_pairs = n_pairs
        self.margin = margin
        self.flip_enhance = flip_enhance
        self.n_cells = n_cells
        self.rng = np.random.RandomState(seed)

        self.X = torch.tensor(
            encode_sequences(sequences), dtype=torch.float32)

        self.valid_indices = {}
        for cid in range(n_cells):
            if cid in mrl_dict:
                valid = ~np.isnan(mrl_dict[cid])
                self.valid_indices[cid] = np.where(valid)[0]

        self.flip_pairs = self._find_flip_pairs() if flip_enhance else []
        self._build_pairs()

    def _get_intersection_indices(self):
        masks = []
        for cid in range(self.n_cells):
            if cid in self.mrl_dict:
                masks.append(~np.isnan(self.mrl_dict[cid]))
        if len(masks) == self.n_cells:
            return np.where(np.logical_and.reduce(masks))[0]
        return np.arange(len(self.sequences))

    def _find_flip_pairs(self):
        intersection = self._get_intersection_indices()
        n_scan = min(50000, len(intersection) * 10)
        flip_pairs = []
        for _ in range(n_scan):
            i, j = self.rng.choice(intersection, size=2, replace=False)
            labels = []
            for cid in range(self.n_cells):
                if (cid in self.mrl_dict
                        and i in self.valid_indices[cid]
                        and j in self.valid_indices[cid]):
                    labels.append(
                        1 if self.mrl_dict[cid][i]
                        > self.mrl_dict[cid][j] else 0)
            if len(labels) >= 2 and len(set(labels)) > 1:
                flip_pairs.append((int(i), int(j)))
        return flip_pairs

    def _build_pairs(self):
        pairs = []
        n_flip = min(len(self.flip_pairs), int(self.n_pairs * 0.15))

        if n_flip > 0:
            for _ in range(n_flip):
                i, j = self.flip_pairs[
                    self.rng.randint(0, len(self.flip_pairs))]
                available = [
                    cid for cid in range(self.n_cells)
                    if cid in self.valid_indices
                    and i in self.valid_indices[cid]
                    and j in self.valid_indices[cid]]
                if available:
                    cid = available[self.rng.randint(0, len(available))]
                    label = 1.0 if self.mrl_dict[cid][i] \
                        > self.mrl_dict[cid][j] else 0.0
                    pairs.append((int(i), int(j), cid, label))

        attempts = 0
        while len(pairs) < self.n_pairs and attempts < self.n_pairs * 20:
            cid = self.rng.randint(0, self.n_cells)
            if cid not in self.valid_indices:
                attempts += 1
                continue
            valid_idx = self.valid_indices[cid]
            if len(valid_idx) < 2:
                attempts += 1
                continue
            i, j = self.rng.choice(valid_idx, size=2, replace=False)
            diff = abs(float(self.mrl_dict[cid][i]
                             - self.mrl_dict[cid][j]))
            if diff < self.margin:
                attempts += 1
                continue
            label = 1.0 if self.mrl_dict[cid][i] \
                > self.mrl_dict[cid][j] else 0.0
            pairs.append((int(i), int(j), cid, label))
            attempts += 1

        self.pairs = pairs

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        i, j, cid, label = self.pairs[idx]
        return (self.X[i], self.X[j],
                torch.tensor(cid, dtype=torch.long),
                torch.tensor(label, dtype=torch.float32))
