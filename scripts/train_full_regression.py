# -*- coding: utf-8 -*-
"""Entry point: train the full regression model (scorer for the w/o PCM
ablation).

Produces the full model weights, the standardisation parameters and the fixed
CDF reference pool.

Usage
-----
python scripts/train_full_regression.py \\
    --data data/HEK293T_preprocessed_data.csv \\
    --ckpt checkpoints/reg_full_HEK293T.pt \\
    --cdf checkpoints/reg_cdf_ref.npy \\
    --scaler checkpoints/reg_scaler.json
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pcesto.training import train_full_regression


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True)
    p.add_argument("--ckpt", required=True, help="output path for the model")
    p.add_argument("--cdf", required=True, help="path for the CDF reference npy")
    p.add_argument("--scaler", required=True,
                   help="path for the standardisation JSON")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--n-cdf-ref", type=int, default=10000)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_full_regression(
        args.data, args.ckpt, args.cdf, args.scaler,
        epochs=args.epochs, n_cdf_ref=args.n_cdf_ref, seed=args.seed)
