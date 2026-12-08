# -*- coding: utf-8 -*-
"""Example: multi-cell universal / targeted beam search (cell-conditioned PCM
plus MLC).

Usage
-----
# universal (worst-case guarantee across the three cell types)
python scripts/optimize_four_mode.py --mode universal \\
    --pcm checkpoints/cellheaded_bt_pcm.pt \\
    --mlc checkpoints/mlc_HEK293T.pt \\
    --seed ACATTTGCTTCTGACACAACTGTGTTCACTAGCAACCTCAAACAGACACC

# targeted (HEK293T as the target; HepG2 / T_cell also available)
python scripts/optimize_four_mode.py --mode targeted --target-cell HEK293T \\
    --pcm checkpoints/cellheaded_bt_pcm.pt --mlc checkpoints/mlc_HEK293T.pt
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pcesto import (
    CellConditionedPCM, MultiLevelClassifier, FourModeBeamSearch,
)
from pcesto.config import BETA_GLOBIN, CELL_TYPES


def parse_args():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    parser = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pcm", default=os.path.join(
        root, "checkpoints", "cellheaded_bt_pcm.pt"),
        help="path to the cell-conditioned PCM weights")
    parser.add_argument("--mlc", default=os.path.join(
        root, "checkpoints", "mlc_HEK293T.pt"),
        help="path to the MLC weights")
    parser.add_argument("--seed", default=BETA_GLOBIN)
    parser.add_argument("--mode", choices=["universal", "targeted"],
                        default="universal")
    parser.add_argument("--target-cell", choices=CELL_TYPES,
                        default="HEK293T")
    parser.add_argument("--contrast-lambda", type=float, default=2.0)
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    pcm = CellConditionedPCM(freeze_encoder=True)
    pcm.load_state_dict(torch.load(
        args.pcm, map_location=device, weights_only=True))
    pcm.to(device)

    mlc = MultiLevelClassifier(n_classes=3)
    mlc.load_state_dict(torch.load(
        args.mlc, map_location=device, weights_only=True))
    mlc.to(device)

    optimizer = FourModeBeamSearch(
        pcm, mlc_model=mlc, contrast_lambda=args.contrast_lambda,
        device=device)

    internal_mode = "universal" if args.mode == "universal" \
        else "targeted_contrast"
    target = None if args.mode == "universal" else args.target_cell
    optimized, history = optimizer.optimize(
        args.seed, mode=internal_mode, target_cell=target, verbose=True)

    final = history["final"]
    print("\nseed     :", args.seed)
    print("optimized:", optimized)
    print("mode:", args.mode, "| stop:", final["stop_reason"],
          "| steps:", final["n_steps"],
          "| hamming:", final["hamming"])
    print("per-cell probabilities:",
          {c: round(p, 3) for c, p in final["probabilities"].items()})


if __name__ == "__main__":
    main()
