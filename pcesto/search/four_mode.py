# -*- coding: utf-8 -*-
"""Multi-cell beam search with two modes: universal and targeted.

The beam-search framework is reused unchanged; only the
cell-conditioned scoring function and the number of MLC-retained candidates
differ:
  - universal: take the minimum pairwise probability across the three cell
    types (minimax, i.e. the worst-case guarantee);
  - targeted_contrast: maximize the probability in the target cell while a
    contrast term widens the gap to the mean of the non-target cells,
        objective = p_target + lambda * (p_target - mean(p_others))
Candidate generation, double mutants, the uAUG-non-increasing hard constraint,
constraint penalty, beam width and patience are identical to the single-cell
framework. The universal mode retains 100 MLC candidates, the targeted mode
200.
"""
import random
import zlib

import numpy as np
import torch
import torch.nn.functional as F

from ..config import (
    BEAM_WIDTH, BEAM_MAX_STEPS, BEAM_PATIENCE, RANDOM_SEED,
    SEQ_LEN, N_DOUBLE_PER_SEQ, N_TOP_BEAM_FOR_DOUBLE,
    CELL_TYPES, CELL_TO_ID, CONTRAST_LAMBDA,
    MLC_TOP_K_UNIVERSAL, MLC_TOP_K_TARGETED,
)
from ..constraints import (
    compute_penalty, generate_all_point_mutants, is_valid_sequence,
)
from ..encoding import encode_sequences


class FourModeBeamSearch:
    """Multi-cell universal/targeted beam search (cell-conditioned PCM plus
    MLC)."""

    def __init__(self, pcm_model, mlc_model=None, beam_width=BEAM_WIDTH,
                 max_steps=BEAM_MAX_STEPS, patience=BEAM_PATIENCE,
                 contrast_lambda=CONTRAST_LAMBDA, device=None):
        self.pcm = pcm_model
        self.pcm.eval()
        self.mlc = mlc_model
        if self.mlc is not None:
            self.mlc.eval()
        self.beam_width = beam_width
        self.max_steps = max_steps
        self.patience = patience
        self.contrast_lambda = float(contrast_lambda)
        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu")
        self.history = None

    @staticmethod
    def _make_rng(seed_sequence):
        crc = zlib.crc32(seed_sequence.encode("utf-8")) & 0xFFFFFFFF
        return random.Random(RANDOM_SEED * 1_000_003 + crc)

    @staticmethod
    def _count_uaug(sequence):
        return sum(1 for pos in range(len(sequence) - 2)
                   if sequence[pos:pos + 3] == "ATG")

    def cell_probabilities(self, candidates, ref):
        """Pairwise probabilities of the candidates (relative to ref) in the
        three cell types, with shape (n, 3)."""
        if not candidates:
            return np.empty((0, len(CELL_TYPES)), dtype=float)
        sequences = list(candidates) + [ref]
        x = torch.tensor(
            encode_sequences(sequences), dtype=torch.float32,
            device=self.device)
        with torch.no_grad():
            hidden = self.pcm.encoder(x)
            columns = []
            for cell in CELL_TYPES:
                cell_id = torch.full(
                    (len(sequences),), CELL_TO_ID[cell],
                    dtype=torch.long, device=self.device)
                cell_embedding = self.pcm.cell_embedding(cell_id)
                scores = self.pcm.score_head(
                    torch.cat([hidden, cell_embedding], dim=1))
                columns.append(
                    torch.sigmoid(scores[:-1] - scores[-1]).squeeze(1))
            return torch.stack(columns, dim=1).cpu().numpy().astype(float)

    def objective_from_probabilities(self, probabilities, mode,
                                     target_cell=None):
        probs = np.asarray(probabilities, dtype=float)
        if mode == "universal":
            return probs.min(axis=-1)
        if mode != "targeted_contrast":
            raise ValueError(
                "mode must be 'universal' or 'targeted_contrast'")
        if target_cell not in CELL_TYPES:
            raise ValueError("targeted mode requires a valid target cell")
        target_index = CELL_TYPES.index(target_cell)
        other_indices = [i for i in range(len(CELL_TYPES))
                         if i != target_index]
        p_target = probs[..., target_index]
        other_mean = probs[..., other_indices].mean(axis=-1)
        return p_target + self.contrast_lambda * (p_target - other_mean)

    @staticmethod
    def _base_record(sequence, probabilities, seed):
        probs = {cell: float(probabilities[i])
                 for i, cell in enumerate(CELL_TYPES)}
        hamming = int(sum(a != b for a, b in zip(sequence, seed)))
        return {
            "sequence": sequence,
            "probabilities": probs,
            "hamming": hamming,
            "edited": hamming > 0,
        }

    def _universal_record(self, sequence, probabilities, seed):
        record = self._base_record(sequence, probabilities, seed)
        cell_goals = {
            cell: record["probabilities"][cell] > 0.5
            for cell in CELL_TYPES}
        min_probability = float(np.min(probabilities))
        record.update({
            "cell_goals": cell_goals,
            "min_probability": min_probability,
            "universal_goal": bool(min_probability > 0.5),
        })
        return record

    def _targeted_record(self, sequence, probabilities,
                         target_cell, seed):
        record = self._base_record(sequence, probabilities, seed)
        target_probability = record["probabilities"][target_cell]
        other_probabilities = [
            record["probabilities"][cell]
            for cell in CELL_TYPES if cell != target_cell]
        other_mean = float(np.mean(other_probabilities))
        specificity_ratio = target_probability / max(other_mean, 1e-12)
        record.update({
            "target_cell": target_cell,
            "target_probability": target_probability,
            "other_mean": other_mean,
            "specificity_gap": float(target_probability - other_mean),
            "specificity_ratio": float(specificity_ratio),
            "target_improved": bool(target_probability > 0.5),
            "specific": bool(specificity_ratio > 1.0),
            "joint_success": bool(
                record["edited"]
                and target_probability > 0.5
                and specificity_ratio > 1.0),
        })
        return record

    def make_record(self, sequence, probabilities, mode,
                    target_cell, seed):
        if mode == "universal":
            return self._universal_record(sequence, probabilities, seed)
        return self._targeted_record(
            sequence, probabilities, target_cell, seed)

    def _expand_candidates(self, beam, rng):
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
                base1 = rng.choice(
                    [base for base in "ACGT" if base != seq[pos1]])
                base2 = rng.choice(
                    [base for base in "ACGT" if base != seq[pos2]])
                mutant = (seq[:pos1] + base1 + seq[pos1 + 1:pos2]
                          + base2 + seq[pos2 + 1:])
                if is_valid_sequence(mutant):
                    all_candidates.add(mutant)
        return list(all_candidates)

    def _mlc_filter(self, candidates, top_k):
        if self.mlc is None or len(candidates) <= top_k:
            return candidates
        x = torch.tensor(
            encode_sequences(candidates), dtype=torch.float32,
            device=self.device)
        with torch.no_grad():
            probs = F.softmax(self.mlc(x), dim=1)[:, 2].cpu().numpy()
        sorted_idx = np.argsort(probs)[::-1]
        return [candidates[i] for i in sorted_idx[:top_k]]

    def optimize(self, seed_sequence, mode="universal",
                 target_cell=None, verbose=False):
        if mode not in {"universal", "targeted_contrast"}:
            raise ValueError(
                "mode must be 'universal' or 'targeted_contrast'")
        if mode == "targeted_contrast" and target_cell not in CELL_TYPES:
            raise ValueError(
                "targeted mode requires HEK293T, HepG2 or T_cell")

        rng = self._make_rng(seed_sequence)
        seed_uaug = self._count_uaug(seed_sequence)
        self_probabilities = self.cell_probabilities(
            [seed_sequence], seed_sequence)
        baseline_score = float(self.objective_from_probabilities(
            self_probabilities, mode, target_cell)[0])
        beam = [(seed_sequence, baseline_score)]
        best_seq = seed_sequence
        best_score = baseline_score
        no_improve = 0
        seen = {seed_sequence}
        stop_reason = "max_steps"
        history = {
            "mode": mode,
            "target_cell": target_cell,
            "contrast_lambda": self.contrast_lambda,
            "baseline_score": baseline_score,
            "best_score": [],
            "n_candidates": [],
            "n_after_mlc": [],
            "best_sequence": [],
        }

        for step in range(self.max_steps):
            candidates = self._expand_candidates(beam, rng)
            # hard constraint: uAUG count must not increase
            candidates = [seq for seq in candidates
                          if self._count_uaug(seq) <= seed_uaug]
            mlc_top_k = (MLC_TOP_K_UNIVERSAL if mode == "universal"
                         else MLC_TOP_K_TARGETED)
            history["n_candidates"].append(len(candidates))
            candidates = self._mlc_filter(candidates, top_k=mlc_top_k)
            history["n_after_mlc"].append(len(candidates))
            if not candidates:
                stop_reason = "empty_candidates"
                break

            probabilities = self.cell_probabilities(candidates, best_seq)
            raw_scores = self.objective_from_probabilities(
                probabilities, mode, target_cell)
            scores = np.clip(np.asarray([
                raw_scores[i] - compute_penalty(candidates[i])
                for i in range(len(candidates))]), 0.0, 1.0)
            sorted_index = np.argsort(-scores, kind="stable")
            beam = [
                (candidates[i], float(scores[i]))
                for i in sorted_index[:self.beam_width]]
            seen.update(seq for seq, _ in beam)

            if beam[0][1] > best_score:
                best_score = beam[0][1]
                best_seq = beam[0][0]
                no_improve = 0
            else:
                no_improve += 1

            history["best_score"].append(float(best_score))
            history["best_sequence"].append(best_seq)
            if verbose:
                print(f"Step {step + 1}: best={best_score:.6f}, "
                      f"candidates={len(candidates)}")
            if no_improve >= self.patience:
                stop_reason = "early_stop"
                break

        final_probabilities = self.cell_probabilities(
            [best_seq], seed_sequence)[0]
        final = self.make_record(
            best_seq, final_probabilities, mode, target_cell,
            seed_sequence)
        final.update({
            "n_steps": len(history["best_score"]),
            "stop_reason": stop_reason,
            "candidate_pool_size": len(seen),
        })
        history["final"] = final
        self.history = history
        return best_seq, history
