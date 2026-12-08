# -*- coding: utf-8 -*-
"""Sequence encoding: conversion from base strings to one-hot arrays."""
import numpy as np

from .config import SEQ_LEN

_BASE_TO_ID = {"A": 0, "C": 1, "G": 2, "T": 3}


def one_hot_encode(seq, seq_len=SEQ_LEN):
    """Encode one sequence of length seq_len as a (seq_len, 4) one-hot array."""
    arr = np.zeros((seq_len, 4), dtype=np.float32)
    for i, base in enumerate(seq):
        if base in _BASE_TO_ID:
            arr[i, _BASE_TO_ID[base]] = 1.0
    return arr


def encode_sequences(seqs, seq_len=SEQ_LEN):
    """Encode a batch of sequences as an (n, seq_len, 4) one-hot array."""
    return np.array([one_hot_encode(s, seq_len) for s in seqs],
                    dtype=np.float32)
