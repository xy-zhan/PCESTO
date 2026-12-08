# -*- coding: utf-8 -*-
"""Entry point: train the MLC (multi-level classifier).

Usage
-----
python scripts/train_mlc.py \\
    --data data/HEK293T_preprocessed_data.csv \\
    --encoder checkpoints/ckpt_regression_HEK293T.pt \\
    --out checkpoints/mlc_HEK293T.pt
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pcesto.training import train_mlc


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True)
    p.add_argument("--encoder", default=None,
                   help="stage-1 encoder weights (optional but recommended)")
    p.add_argument("--out", required=True)
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_mlc(
        args.data, args.out, encoder_ckpt=args.encoder,
        epochs=args.epochs, lr=args.lr, seed=args.seed)
