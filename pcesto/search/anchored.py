# -*- coding: utf-8 -*-
"""Beam search, the core optimization framework of PCESTO.

Before scoring, any candidate whose uAUG count exceeds that of the original
seed is removed by a hard filter, so the search proceeds inside the feasible
region where the uAUG count never increases. Rationale: the constraint penalty
only starts above 2 uAUGs, so a seed with 0 uAUGs would be free to acquire one
or two during the search, whereas removing uAUGs accounts for most of the
full-length translation gain (Fig. 3E).

Per-step procedure (matches the Method section and Fig. 1B):
  1. all single-base mutants of every sequence in the beam (150 each);
  2. 100 randomly sampled double mutants for each of the top-3 beam sequences;
  3. hard filter: the uAUG count must not increase;
  4. when more than 100 candidates remain, pre-filter them by MLC high-TE
     probability;
  5. score candidates against the current best with the PCM, subtract the
     constraint penalty and clip to [0, 1];
  6. keep the top 10 as the new beam; stop after 3 consecutive steps without
     improvement, with a maximum of 15 steps.
The random stream for double mutants is derived from the CRC32 of the seed
sequence, so optimization is fully reproducible for a given seed.
"""
import zlib
import random

import numpy as np
import torch
import torch.nn.functional as F

from ..config import (
    BEAM_WIDTH, BEAM_MAX_STEPS, BEAM_PATIENCE,
    N_DOUBLE_PER_SEQ, RANDOM_SEED, SEQ_LEN,
    N_TOP_BEAM_FOR_DOUBLE, MLC_TRIGGER_SIZE,
)
from ..constraints import (
    generate_all_point_mutants, is_valid_sequence, compute_penalty,
)
from ..encoding import encode_sequences


class AnchoredBeamSearchOptimizer:
    """Beam search optimizer (single-cell PCM + MLC)."""

    def __init__(self, pcm_model, mlc_model=None,
                 beam_width=BEAM_WIDTH, max_steps=BEAM_MAX_STEPS,
                 patience=BEAM_PATIENCE, device=None):
        self.pcm = pcm_model
        self.pcm.eval()
        self.mlc = mlc_model
        if self.mlc is not None:
            self.mlc.eval()
        self.beam_width = beam_width
        self.max_steps = max_steps
        self.patience = patience
        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu")
        self.history = None

    @staticmethod
    def _make_rng(seed_sequence):
        """Derive a deterministic random stream from the seed sequence.

        Stable across processes, since it does not depend on Python hash
        randomization.
        """
        crc = zlib.crc32(seed_sequence.encode("utf-8")) & 0xFFFFFFFF
        return random.Random(RANDOM_SEED * 1_000_003 + crc)

    @staticmethod
    def _count_uaug(seq):
        return sum(1 for i in range(len(seq) - 2)
                   if seq[i:i + 3] == "ATG")

    def optimize(self, seed_sequence, use_mlc_filter=True, verbose=True):
        rng = self._make_rng(seed_sequence)
        seed_uaug = self._count_uaug(seed_sequence)

        beam = [(seed_sequence, 0.5)]
        best_seq = seed_sequence
        best_score = 0.5
        no_improve = 0
        step_history = {
            "beam_scores": [], "best_score": [],
            "n_candidates": [], "best_sequence": [],
        }

        for step in range(self.max_steps):
            # 1. all single-base mutants
            all_candidates = set()
            for seq, _ in beam:
                for mutant in generate_all_point_mutants(seq):
                    if is_valid_sequence(mutant):
                        all_candidates.add(mutant)

            # 1b. double mutants (separate rng, applied to the top-3 beam)
            top_beam = sorted(
                beam, key=lambda x: x[1], reverse=True
            )[:N_TOP_BEAM_FOR_DOUBLE]
            for seq, _ in top_beam:
                for _ in range(N_DOUBLE_PER_SEQ):
                    pos1, pos2 = rng.sample(range(SEQ_LEN), 2)
                    b1 = rng.choice(
                        [b for b in ("A", "C", "G", "T")
                         if b != seq[pos1]])
                    b2 = rng.choice(
                        [b for b in ("A", "C", "G", "T")
                         if b != seq[pos2]])
                    mutant = (seq[:pos1] + b1
                             + seq[pos1 + 1:pos2] + b2
                             + seq[pos2 + 1:])
                    if is_valid_sequence(mutant):
                        all_candidates.add(mutant)

            # 2. hard constraint: uAUG count must not increase
            candidates = [c for c in all_candidates
                          if self._count_uaug(c) <= seed_uaug]
            step_history["n_candidates"].append(len(candidates))

            if not candidates:
                no_improve += 1
                if no_improve >= self.patience:
                    break
                continue

            # 3. MLC pre-filtering
            if (use_mlc_filter and self.mlc is not None
                    and len(candidates) > MLC_TRIGGER_SIZE):
                candidates = self._mlc_filter(
                    candidates,
                    top_k=max(MLC_TRIGGER_SIZE, self.beam_width * 5))

            # 4. PCM scoring plus constraint penalty
            scores = self._pcm_score_candidates(candidates, best_seq)
            step_history["beam_scores"].append(float(max(scores)))

            # 5. keep the top-K
            sorted_idx = np.argsort(scores)[::-1]
            top_idx = sorted_idx[:self.beam_width]
            beam = [(candidates[i], scores[i]) for i in top_idx]

            # 6. update the best sequence
            top_score = beam[0][1]
            if top_score > best_score:
                best_score = top_score
                best_seq = beam[0][0]
                no_improve = 0
            else:
                no_improve += 1

            step_history["best_score"].append(float(best_score))
            step_history["best_sequence"].append(best_seq)

            if verbose:
                print(f"  step {step + 1:2d} cand={len(candidates):4d} "
                      f"best={best_score:.4f}")

            if no_improve >= self.patience:
                if verbose:
                    print(f"  early stop at step {step + 1}")
                break

        step_history["steps_run"] = len(step_history["best_score"])
        self.history = step_history
        return best_seq, step_history

    def _mlc_filter(self, candidates, top_k=100):
        x = torch.tensor(
            encode_sequences(candidates), dtype=torch.float32,
            device=self.device)
        with torch.no_grad():
            probs = F.softmax(self.mlc(x), dim=1)[:, 2].cpu().numpy()
        idx = np.argsort(probs)[::-1]
        return [candidates[i] for i in idx[:top_k]]

    def _pcm_score_candidates(self, candidates, reference, batch_size=256):
        n = len(candidates)
        scores = np.zeros(n)
        x_cand = torch.tensor(
            encode_sequences(candidates), dtype=torch.float32,
            device=self.device)
        x_ref = torch.tensor(
            encode_sequences([reference] * n), dtype=torch.float32,
            device=self.device)
        with torch.no_grad():
            for start in range(0, n, batch_size):
                end = min(start + batch_size, n)
                probs = self.pcm.predict_prob(
                    x_cand[start:end], x_ref[start:end]
                ).squeeze().cpu().numpy()
                scores[start:end] = probs
        for i, seq in enumerate(candidates):
            scores[i] = max(scores[i] - compute_penalty(seq), 0.0)
        return scores
