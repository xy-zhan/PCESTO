# -*- coding: utf-8 -*-
"""PCESTO: pairwise comparison-enhanced sequence translation optimizer for
5' UTR translation efficiency.

Public API
----------
Encoding and encoder:
    one_hot_encode, encode_sequences, SharedEncoder, PositionalEncoding
Models:
    PairwiseComparisonModel (PCM), MultiLevelClassifier (MLC),
    RegressionModel, CellConditionedPCM
Beam search:
    AnchoredBeamSearchOptimizer, AnchoredRegBeamSearchOptimizer,
    FourModeBeamSearch
Constraints:
    compute_penalty, generate_all_point_mutants, is_valid_sequence
"""
from .config import SEQ_LEN, CELL_TYPES
from .encoding import one_hot_encode, encode_sequences
from .layers import PositionalEncoding
from .encoder import SharedEncoder
from .constraints import (
    compute_penalty, generate_all_point_mutants, is_valid_sequence,
)
from .models import (
    PairwiseComparisonModel, MultiLevelClassifier,
    RegressionModel, CellConditionedPCM,
)
from .search import (
    AnchoredBeamSearchOptimizer, AnchoredRegBeamSearchOptimizer,
    FourModeBeamSearch,
)

__all__ = [
    "SEQ_LEN",
    "CELL_TYPES",
    "one_hot_encode",
    "encode_sequences",
    "PositionalEncoding",
    "SharedEncoder",
    "compute_penalty",
    "generate_all_point_mutants",
    "is_valid_sequence",
    "PairwiseComparisonModel",
    "MultiLevelClassifier",
    "RegressionModel",
    "CellConditionedPCM",
    "AnchoredBeamSearchOptimizer",
    "AnchoredRegBeamSearchOptimizer",
    "FourModeBeamSearch",
]

__version__ = "1.0.0"
