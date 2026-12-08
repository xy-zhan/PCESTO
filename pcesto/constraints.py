# -*- coding: utf-8 -*-
"""Biological constraints and mutation utilities: candidate generation,
validity checks and constraint penalties.

The penalty combines the three constraint terms of the paper (Eq. 10):
  - the full set of single-base mutants (50 x 3 = 150);
  - three soft constraints (uAUG count, GC content, homopolymer run) with
    their corresponding penalties;
  - basic sequence validity checking.
"""
import re

from .config import SEQ_LEN, GC_MIN, GC_MAX, MAX_HOMOPOLYMER_RUN, MAX_UAUG_SOFT

BASES = ["A", "C", "G", "T"]


def generate_all_point_mutants(seq):
    """Generate all single-base mutants of a sequence (50 x 3 = 150)."""
    mutants = []
    for pos in range(len(seq)):
        for new_base in BASES:
            if new_base != seq[pos]:
                mutants.append(seq[:pos] + new_base + seq[pos + 1:])
    return mutants


def is_valid_sequence(seq):
    """Basic validity: length 50 and only A/C/G/T."""
    if len(seq) != SEQ_LEN:
        return False
    return all(b in BASES for b in seq)


def check_homopolymer(seq, max_run=MAX_HOMOPOLYMER_RUN):
    """Detect runs of identical bases of length >= max_run."""
    violations = []
    for base in BASES:
        for match in re.finditer(base * max_run, seq):
            violations.append(f"{base}x{len(match.group())}")
    return len(violations) == 0, violations


def check_uaug_content(seq):
    """Count upstream ATG (uAUG) sites; the soft limit is 2."""
    positions = [m.start() for m in re.finditer("ATG", seq)]
    return len(positions) <= MAX_UAUG_SOFT, len(positions), positions


def check_gc_content(seq, min_gc=GC_MIN, max_gc=GC_MAX):
    """Check whether GC content falls within [min_gc, max_gc]."""
    gc = (seq.count("G") + seq.count("C")) / len(seq)
    return min_gc <= gc <= max_gc, gc


def compute_penalty(seq, w_uaug=0.2, w_gc=1.0, w_homo=0.1):
    """Compute the constraint penalty: more than 2 uAUGs, GC out of range,
    or homopolymer violations."""
    penalty = 0.0
    _, uaug_count, _ = check_uaug_content(seq)
    if uaug_count > MAX_UAUG_SOFT:
        penalty += (uaug_count - MAX_UAUG_SOFT) * w_uaug

    _, gc = check_gc_content(seq)
    if gc < GC_MIN:
        penalty += (GC_MIN - gc) * w_gc * 10
    elif gc > GC_MAX:
        penalty += (gc - GC_MAX) * w_gc * 10

    homo_ok, violations = check_homopolymer(seq)
    if not homo_ok:
        penalty += len(violations) * w_homo
    return penalty
