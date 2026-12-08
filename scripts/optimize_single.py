# -*- coding: utf-8 -*-
"""Example: run the beam search on one 50 nt seed sequence
(single-cell PCM plus MLC).

Usage
-----
python scripts/optimize_single.py \\
    --pcm checkpoints/pcm_HEK293T_bt.pt \\
    --mlc checkpoints/mlc_HEK293T.pt \\
    --seed ACATTTGCTTCTGACACAACTGTGTTCACTAGCAACCTCAAACAGACACC

The weight paths may be omitted, in which case the files of the same name under
checkpoints/ are used. Pass --no-mlc to disable MLC pre-filtering.
"""
import argparse
import os
import sys

import torch

# Allow locating the pcesto package at the repository root when run directly
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pcesto import (
    PairwiseComparisonModel, MultiLevelClassifier,
    AnchoredBeamSearchOptimizer,
)
from pcesto.config import BETA_GLOBIN


def parse_args():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    parser = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pcm", default=os.path.join(root, "checkpoints",
                                                      "pcm_HEK293T_bt.pt"),
                        help="path to the PCM weights")
    parser.add_argument("--mlc", default=os.path.join(root, "checkpoints",
                                                      "mlc_HEK293T.pt"),
                        help="path to the MLC weights")
    parser.add_argument("--seed", default=BETA_GLOBIN,
                        help="50 nt seed sequence")
    parser.add_argument("--beam-width", type=int, default=10)
    parser.add_argument("--max-steps", type=int, default=15)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--no-mlc", action="store_true",
                        help="disable MLC pre-filtering (w/o MLC ablation)")
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    pcm = PairwiseComparisonModel()
    pcm.load_state_dict(torch.load(
        args.pcm, map_location=device, weights_only=True))
    pcm.to(device)

    mlc = None
    if not args.no_mlc:
        mlc = MultiLevelClassifier(n_classes=3)
        mlc.load_state_dict(torch.load(
            args.mlc, map_location=device, weights_only=True))
        mlc.to(device)

    optimizer = AnchoredBeamSearchOptimizer(
        pcm, mlc_model=mlc, beam_width=args.beam_width,
        max_steps=args.max_steps, patience=args.patience, device=device)

    optimized, history = optimizer.optimize(
        args.seed, use_mlc_filter=not args.no_mlc, verbose=True)

    hamming = sum(a != b for a, b in zip(args.seed, optimized))
    print("\nseed     :", args.seed)
    print("optimized:", optimized)
    print(f"steps={history['steps_run']}  hamming={hamming}")


if __name__ == "__main__":
    main()
