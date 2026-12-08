# -*- coding: utf-8 -*-
"""Entry point: stage-1 regression encoder pretraining.

Usage
-----
python scripts/train_encoder.py \\
    --data data/HEK293T_preprocessed_data.csv \\
    --out checkpoints/ckpt_regression_HEK293T.pt
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pcesto.training import train_encoder


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="CSV with sequence and MRL")
    p.add_argument("--out", required=True,
                   help="output path for the encoder weights")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_encoder(args.data, args.out, epochs=args.epochs,
                  lr=args.lr, seed=args.seed)
