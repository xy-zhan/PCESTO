# -*- coding: utf-8 -*-
"""Entry point: train the multi-cell PCM (cell-conditioned pairwise comparison
model).

Usage
-----
python scripts/train_multicell.py \\
    --encoder checkpoints/ckpt_regression_HEK293T.pt \\
    --out checkpoints/cellheaded_bt_pcm.pt \\
    --hek data/HEK293T_preprocessed_data.csv \\
    --hepg data/HepG2_preprocessed_data.csv \\
    --tcell data/T_cell_preprocessed_data.csv
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pcesto.training import train_multicell
from pcesto.config import CELL_TYPES


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--encoder", required=True,
                   help="stage-1 encoder weights")
    p.add_argument("--out", required=True)
    p.add_argument("--hek", required=True, help="HEK293T CSV")
    p.add_argument("--hepg", required=True, help="HepG2 CSV")
    p.add_argument("--tcell", required=True, help="T cell CSV")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    csv_paths = {
        "HEK293T": args.hek,
        "HepG2": args.hepg,
        "T_cell": args.tcell,
    }
    train_multicell(
        csv_paths, args.encoder, args.out,
        epochs=args.epochs, seed=args.seed)
