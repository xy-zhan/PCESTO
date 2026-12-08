# -*- coding: utf-8 -*-
"""Multi-cell PCM training (cell-conditioned pairwise comparison model).

Loads and freezes the stage-1 encoder, then trains the cell embedding (32-D,
learning rate 1e-5) and the score head (1e-4) for 30 epochs with the pairwise
BCE loss. Pairs are built jointly across the three cell types (150k training,
15k validation), and the training set includes 15% flipped-pair augmentation.
The best checkpoint is selected by validation pairwise accuracy.
"""

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..config import RANDOM_SEED, CELL_TYPES
from ..models.multicell import CellConditionedPCM
from . import common
from .datasets import MultiCellPairDataset


def build_multicell_data(csv_paths):
    """Build the union of sequences and the cell_id -> MRL arrays (NaN for
    missing) from the three per-cell CSVs.

    csv_paths: {cell name: csv path}; the key order must follow CELL_TYPES.
    """
    frames = {}
    for cell in CELL_TYPES:
        frames[cell] = common.load_utrr_csv(
            csv_paths[cell], require_positive=True)

    all_seqs = set()
    for df in frames.values():
        all_seqs.update(df["sequence"].tolist())
    sequences = sorted(all_seqs)

    mrl_lookup = {seq: {} for seq in sequences}
    for cell, df in frames.items():
        for _, row in df.iterrows():
            mrl_lookup[row["sequence"]][cell] = row["MRL"]

    mrl_dict = {}
    for cid, cell in enumerate(CELL_TYPES):
        arr = np.full(len(sequences), np.nan, dtype=np.float32)
        for i, seq in enumerate(sequences):
            if cell in mrl_lookup[seq]:
                arr[i] = mrl_lookup[seq][cell]
        mrl_dict[cid] = arr
    return sequences, mrl_dict


def train_multicell(csv_paths, encoder_ckpt, out_path, epochs=30,
                    batch_size=128, lr_cell_emb=1e-5, lr_head=1e-4,
                    weight_decay=1e-5, n_pairs_train=150000,
                    n_pairs_val=15000, seed=RANDOM_SEED):
    device = common.get_device()
    common.set_seed(seed)

    sequences, mrl_dict = build_multicell_data(csv_paths)
    n_total = len(sequences)
    indices = np.arange(n_total)
    from sklearn.model_selection import train_test_split
    train_idx, temp_idx = train_test_split(
        indices, test_size=0.2, random_state=seed)
    val_idx, _ = train_test_split(
        temp_idx, test_size=0.5, random_state=seed)

    def subset(idx):
        return {cid: arr[idx] for cid, arr in mrl_dict.items()}

    train_seqs = [sequences[i] for i in train_idx]
    train_loader = DataLoader(
        MultiCellPairDataset(
            train_seqs, subset(train_idx), n_pairs=n_pairs_train,
            flip_enhance=True, seed=seed),
        batch_size=batch_size, shuffle=True)
    val_seqs = [sequences[i] for i in val_idx]
    val_loader = DataLoader(
        MultiCellPairDataset(
            val_seqs, subset(val_idx), n_pairs=n_pairs_val,
            flip_enhance=False, seed=seed + 1),
        batch_size=batch_size)

    from ..encoder import SharedEncoder
    encoder = SharedEncoder()
    encoder.load_state_dict(
        torch.load(encoder_ckpt, map_location=device,
                   weights_only=True))
    model = CellConditionedPCM(
        encoder=encoder, n_cells=len(CELL_TYPES),
        freeze_encoder=True).to(device)
    print(f"[multicell] loaded frozen stage-1 encoder -> {encoder_ckpt}")

    criterion = torch.nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW([
        {"params": [p for n, p in model.named_parameters()
                    if "cell_embedding" in n and p.requires_grad],
         "lr": lr_cell_emb},
        {"params": [p for n, p in model.named_parameters()
                    if "cell_embedding" not in n and p.requires_grad],
         "lr": lr_head},
    ], weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, "min", patience=5, factor=0.5)

    best_acc, best_state = 0.0, None
    for epoch in range(epochs):
        model.train()
        tl = 0.0
        for x_a, x_b, cid, label in train_loader:
            x_a = x_a.to(device)
            x_b = x_b.to(device)
            cid = cid.to(device)
            label = label.to(device)
            optimizer.zero_grad()
            logit = model(x_a, x_b, cid)
            loss = criterion(logit.squeeze(), label)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            tl += loss.item()
        tl /= len(train_loader)

        model.eval()
        vl, correct, count = 0.0, 0, 0
        with torch.no_grad():
            for x_a, x_b, cid, label in val_loader:
                x_a = x_a.to(device)
                x_b = x_b.to(device)
                cid = cid.to(device)
                label = label.to(device)
                logit = model(x_a, x_b, cid)
                vl += criterion(logit.squeeze(), label).item()
                pred = (logit > 0).float().squeeze()
                correct += (pred == label).sum().item()
                count += label.size(0)
        vl /= len(val_loader)
        va = correct / count if count else 0.0
        scheduler.step(vl)
        marker = ""
        if va > best_acc:
            best_acc = va
            best_state = {k: v.cpu().clone()
                          for k, v in model.state_dict().items()}
            marker = " *"
        print(f"[multicell] epoch {epoch + 1:2d} train={tl:.4f} "
              f"val_loss={vl:.4f} val_acc={va:.4f}{marker}", flush=True)

    common.ensure_parent_dir(out_path)
    torch.save(best_state, out_path)
    print(f"[multicell] saved -> {out_path}  best val_acc={best_acc:.4f}")
    return out_path
