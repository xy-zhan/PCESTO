# -*- coding: utf-8 -*-
"""Entry point: train the single-cell PCM (pairwise comparison model).

Usage
-----
python scripts/train_pcm.py \\
    --data data/HEK293T_preprocessed_data.csv \\
    --encoder checkpoints/ckpt_regression_HEK293T.pt \\
    --out checkpoints/pcm_HEK293T_bt.pt
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pcesto.training import train_pcm


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True)
    p.add_argument("--encoder", required=True,
                   help="stage-1 encoder weights")
    p.add_argument("--out", required=True)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--lr-encoder", type=float, default=1e-5)
    p.add_argument("--lr-head", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_pcm(
        args.data, args.encoder, args.out, epochs=args.epochs,
        lr_encoder=args.lr_encoder, lr_head=args.lr_head, seed=args.seed)
