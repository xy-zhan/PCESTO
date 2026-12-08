# -*- coding: utf-8 -*-
"""PCESTO global configuration: sequence length, model and beam-search
hyperparameters, and cell-type definitions.

This file holds only constants related to model architecture and search
algorithms. It contains no project-specific absolute paths; checkpoint paths
are passed explicitly by the caller (scripts/ or any higher-level code).
"""

# -- Sequence and randomness ------------------------------------------------
SEQ_LEN = 50
RANDOM_SEED = 42

# -- Beam search (matches the Method section and Fig. 1B) -------------------
BEAM_WIDTH = 10          # beam width: candidates kept at each step
BEAM_MAX_STEPS = 15      # maximum iterations per seed
BEAM_PATIENCE = 3        # early stop after 3 consecutive steps without gain
N_DOUBLE_PER_SEQ = 100   # sampled double mutants per top-3 beam sequence
N_TOP_BEAM_FOR_DOUBLE = 3
MLC_TRIGGER_SIZE = 100   # MLC pre-filtering is triggered above this size

# -- Multi-cell four-mode parameters ---------------------------------------
CONTRAST_LAMBDA = 2.0    # weight of the contrast term in targeted mode
MLC_TOP_K_UNIVERSAL = 100
MLC_TOP_K_TARGETED = 200

# -- Cell types (cell-conditioned model) -----------------------------------
CELL_TYPES = ["HEK293T", "HepG2", "T_cell"]
CELL_TO_ID = {"HEK293T": 0, "HepG2": 1, "T_cell": 2}
ID_TO_CELL = {0: "HEK293T", 1: "HepG2", 2: "T_cell"}
CELL_EMB_DIM = 32

# -- Biological constraint thresholds (same defaults as constraints.py) ----
GC_MIN = 0.30
GC_MAX = 0.70
MAX_HOMOPOLYMER_RUN = 4
MAX_UAUG_SOFT = 2

# -- Positive control: human beta-globin 5' UTR (50 nt) --------------------
BETA_GLOBIN = "ACATTTGCTTCTGACACAACTGTGTTCACTAGCAACCTCAAACAGACACC"
