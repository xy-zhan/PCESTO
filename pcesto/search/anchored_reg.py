# -*- coding: utf-8 -*-
"""Regression variant of the beam search: the w/o PCM ablation.

Candidate generation, double mutants, the uAUG-non-increasing hard constraint,
MLC pre-filtering, beam width and patience are identical to
AnchoredBeamSearchOptimizer. Only the scoring differs:
  - the regression head predicts MRL, which is mapped to 0-1 by an
    order-preserving CDF over a fixed reference pool, then the constraint
    penalty is subtracted;
  - at the end of the search, regression CDF scores decide between the best
    sequence and the original seed (this variant never uses the PCM).
The CDF is an order-preserving transform, so the ranking among candidates is
determined entirely by the predicted MRL; it merely puts the score on the same
0-1 scale as the PCM so that the constraint penalty and beam logic can be
reused unchanged.
"""
import numpy as np
import torch

from ..config import (
    BEAM_WIDTH, BEAM_MAX_STEPS, BEAM_PATIENCE,
    N_DOUBLE_PER_SEQ, SEQ_LEN,
    N_TOP_BEAM_FOR_DOUBLE, MLC_TRIGGER_SIZE,
)
from ..constraints import (
    generate_all_point_mutants, is_valid_sequence, compute_penalty,
)
from ..encoding import encode_sequences
from .anchored import AnchoredBeamSearchOptimizer


class AnchoredRegBeamSearchOptimizer(AnchoredBeamSearchOptimizer):
    """w/o PCM beam search: regression MRL plus a fixed CDF reference,
    with MLC pre-filtering."""

    def __init__(self, reg_model, cdf_ref, mlc_model=None,
                 beam_width=BEAM_WIDTH, max_steps=BEAM_MAX_STEPS,
                 patience=BEAM_PATIENCE, device=None):
        # The parent __init__ expects a scorer as a placeholder; optimize()
        # below never calls the PCM interface and only uses the regression
        # head through _reg_score_candidates.
        super().__init__(
            reg_model, mlc_model=mlc_model, beam_width=beam_width,
            max_steps=max_steps, patience=patience, device=device)
        self.reg = reg_model
        self.cdf_ref = np.asarray(cdf_ref)

    @torch.no_grad()
    def _reg_score_candidates(self, candidates, batch=512):
        x = torch.tensor(
            encode_sequences(candidates), dtype=torch.float32,
            device=self.device)
        mrl = []
        for s in range(0, len(x), batch):
            mrl.append(self.reg(x[s:s + batch]).squeeze(-1).cpu().numpy())
        mrl = np.concatenate(mrl)
        rank = np.searchsorted(self.cdf_ref, mrl, side="right")
        cdf = rank / (len(self.cdf_ref) + 1)
        return np.array([
            max(cdf[i] - compute_penalty(candidates[i]), 0.0)
            for i in range(len(candidates))])

    @torch.no_grad()
    def _cdf_score_single(self, seq):
        x = torch.tensor(
            encode_sequences([seq]), dtype=torch.float32,
            device=self.device)
        mrl = float(self.reg(x).squeeze().cpu().numpy())
        rank = int(np.searchsorted(self.cdf_ref, mrl, side="right"))
        return rank / (len(self.cdf_ref) + 1)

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
            all_candidates = set()
            for seq, _ in beam:
                for mutant in generate_all_point_mutants(seq):
                    if is_valid_sequence(mutant):
                        all_candidates.add(mutant)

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

            # hard constraint: uAUG count must not increase
            candidates = [c for c in all_candidates
                          if self._count_uaug(c) <= seed_uaug]
            step_history["n_candidates"].append(len(candidates))

            if not candidates:
                no_improve += 1
                if no_improve >= self.patience:
                    break
                continue

            if (use_mlc_filter and self.mlc is not None
                    and len(candidates) > MLC_TRIGGER_SIZE):
                candidates = self._mlc_filter(
                    candidates,
                    top_k=max(MLC_TRIGGER_SIZE, self.beam_width * 5))

            scores = self._reg_score_candidates(candidates)
            step_history["beam_scores"].append(float(max(scores)))

            sorted_idx = np.argsort(scores)[::-1]
            top_idx = sorted_idx[:self.beam_width]
            beam = [(candidates[i], scores[i]) for i in top_idx]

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

        # do-no-harm: decide by the regression CDF score (no PCM involved)
        score_best = self._cdf_score_single(best_seq)
        score_seed = self._cdf_score_single(seed_sequence)
        returned_seed = score_best <= score_seed
        final_seq = seed_sequence if returned_seed else best_seq
        step_history["score_best_vs_seed"] = score_best
        step_history["returned_seed"] = returned_seed
        step_history["steps_run"] = len(step_history["best_score"])
        self.history = step_history
        return final_seq, step_history
