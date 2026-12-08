# PCESTO

**Pairwise comparison-enhanced sequence translation optimizer for 5′ UTR
translation efficiency.**

PCESTO treats 5′ UTR design as a *relative* comparison problem rather than a
regression problem. It does not search for sequences with the highest predicted
mean ribosome load (MRL); at each round it asks whether a candidate translates
better than the current best sequence. A pairwise comparison model (PCM)
outputs the probability that one sequence is better than another, a multi-level
classifier (MLC) screens candidates before they are scored, and a beam search
uses that comparison probability as its objective. Because the objective only
ranks two sequences against each other, the search does not have to extrapolate
an absolute score beyond the range on which the predictor was trained, which is
where regression-based optimization loses contact with the true function at the
high-score tail. Constraint penalties on GC content, uAUG count and homopolymer
runs keep the optimized sequences within the compositional range of natural
5′ UTRs.

## Method overview

- **Shared encoder.** Three 1-D convolutional layers (kernel sizes 7/5/3,
  channels 120/240/120), each followed by ReLU and stride-2 max pooling,
  compress a 50 nt one-hot sequence to 6 positions; the first two are followed
  by dropout (p = 0.2). Sinusoidal positional encoding and one Transformer
  encoder layer follow, and the 6 × 120 output is flattened into a 720-D feature
  vector. The PCM, MLC and regression heads share this encoder.
- **Pairwise comparison model (PCM).** A Siamese, weight-shared structure: both
  sequences pass through the same encoder and the same score head
  (720 → 256 → 1, ReLU and dropout p = 0.1, Xavier initialisation), giving
  scalar scores s(A) and s(B). The comparison probability is
  P(A > B) = σ(s(A) − s(B)).
- **Multi-level classifier (MLC).** Sequences are split into low / medium / high
  translation-efficiency classes at the 0.33 and 0.67 quantiles of the training
  MRL. The head is 720 → 128 → 3 (ReLU, dropout p = 0.3), trained with
  label-smoothed cross-entropy. The MLC takes no part in the ranking; it only
  pre-filters candidates by the probability of the high-efficiency class, which
  cuts the number of scored candidates by roughly an order of magnitude without
  changing the optimization result.
- **Beam search.** The search starts from one seed sequence and keeps a beam of
  10 candidates. Each step generates all single mutants of the beam
  (50 sites × 3 substitutions) plus 100 sampled double mutants for each of the
  top three sequences, and duplicates are merged into one candidate set. A hard
  filter then removes every candidate whose uAUG count exceeds that of the seed,
  so the count can only decrease during optimization. When more than 100
  candidates survive, the MLC keeps the 100 with the highest high-efficiency
  probability. The PCM scores every remaining candidate against the current best
  sequence by the probability that the candidate is better. The constraint
  penalty is subtracted from that probability and the result is clipped to
  [0, 1]. The top 10 sequences form the next beam. The search stops after three
  consecutive steps without improvement, with a maximum of 15 steps.
- **Cell-conditioned PCM.** The encoder is frozen and a 32-D cell-type embedding
  is concatenated with the 720-D sequence feature before the score head, so the
  same sequence receives a different score in each cell type. Universal mode
  takes the minimum probability across the three cell types (worst-case
  guarantee) and the MLC keeps 100 candidates. Targeted mode adds a contrast
  term, p_target + λ·(p_target − mean p_others) with λ = 2, and the MLC keeps
  200 candidates.

## Repository structure

```
PCESTO/
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── pcesto/                     # core package
│   ├── __init__.py
│   ├── config.py              # sequence length, model & beam-search hyperparameters
│   ├── encoding.py            # one-hot encoding
│   ├── layers.py              # positional encoding
│   ├── encoder.py             # SharedEncoder (CNN + Transformer)
│   ├── constraints.py         # mutation generation, validity checks, penalties
│   ├── models/
│   │   ├── __init__.py
│   │   ├── pcm.py             # PairwiseComparisonModel
│   │   ├── mlc.py             # MultiLevelClassifier
│   │   ├── regression.py      # RegressionModel (w/o PCM ablation)
│   │   └── multicell.py       # CellConditionedPCM
│   ├── search/
│   │   ├── __init__.py
│   │   ├── anchored.py        # beam search (core optimizer)
│   │   ├── anchored_reg.py    # regression/CDF variant (w/o PCM)
│   │   └── four_mode.py       # universal / targeted multi-cell search
│   └── training/
│       ├── __init__.py
│       ├── datasets.py        # PairDataset, ClassDataset, MultiCellPairDataset
│       ├── common.py          # device, seeding, reusable epoch loops
│       ├── train_regression.py
│       ├── train_pcm.py
│       ├── train_mlc.py
│       └── train_multicell.py
└── scripts/                   # runnable entry points
    ├── optimize_single.py     # single-cell beam search
    ├── optimize_four_mode.py  # multi-cell beam search
    ├── train_encoder.py       # stage-1 encoder pretraining
    ├── train_pcm.py
    ├── train_mlc.py
    ├── train_multicell.py
    └── train_full_regression.py
```

## Installation

```bash
pip install -r requirements.txt
```

The core package requires only PyTorch and NumPy and runs on CPU; a GPU is used
automatically when available. Trained weights are not bundled: obtain them
separately or regenerate them with the training pipeline below, and pass their
paths to the scripts.

## Training

The models are trained in two stages. The entry points live in `scripts/` and
take explicit data/weight paths, so no project-specific directory is assumed.

```bash
# 1. Stage-1 regression pretraining -> encoder checkpoint
python scripts/train_encoder.py \
    --data data/HEK293T_preprocessed_data.csv \
    --out ckpt_regression_HEK293T.pt

# 2a. Single-cell PCM (encoder fine-tuned at low LR)
python scripts/train_pcm.py \
    --data data/HEK293T_preprocessed_data.csv \
    --encoder ckpt_regression_HEK293T.pt \
    --out pcm_HEK293T_bt.pt

# 2b. MLC (three-class pre-filter)
python scripts/train_mlc.py \
    --data data/HEK293T_preprocessed_data.csv \
    --encoder ckpt_regression_HEK293T.pt \
    --out mlc_HEK293T.pt

# 2c. Cell-conditioned PCM (encoder frozen; three cell CSVs)
python scripts/train_multicell.py \
    --encoder ckpt_regression_HEK293T.pt \
    --out cellheaded_bt_pcm.pt \
    --hek data/HEK293T_preprocessed_data.csv \
    --hepg data/HepG2_preprocessed_data.csv \
    --tcell data/T_cell_preprocessed_data.csv
```

Both stages use AdamW, batch size 128 and gradient clipping at 1.0. Stage 1
fits the standardised MRL with the MSE loss for 20 epochs, halves the learning
rate after 4 epochs without validation improvement, and keeps the encoder
weights of the best epoch. Stage 2 trains the PCM with the pairwise BCE loss for
30 epochs, fine-tuning the encoder at 1e-5 while the score head uses 1e-4, and
halves the learning rate after 5 epochs without validation improvement; the
weight decay is 1e-5 throughout. The MLC is trained for 25 epochs with
label-smoothed cross-entropy. The cell-conditioned PCM keeps the encoder frozen
for 30 epochs and trains the cell embedding at 1e-5 and the score head at 1e-4.

Pairs are drawn only from the training split and labelled by whether the first
sequence has the higher MRL. Training pairs are stratified by the MRL difference
into easy, medium and hard pairs at a 2:5:3 ratio, with no minimum-difference
threshold; validation pairs are drawn at random (200k training, 20k validation).
The cell-conditioned model uses 150k training and 15k validation pairs built
jointly across the three cell types, plus 15% flipped-pair augmentation from
pairs whose label disagrees between cell types. The 20k and 15k test pairs of
the paper are used only for evaluation and are not built by these scripts.

For the w/o PCM ablation, `scripts/train_full_regression.py` trains a full
regression model and writes the scaler and a fixed CDF reference pool.

## Quick start

Single-cell beam search:

```bash
python scripts/optimize_single.py \
    --pcm pcm_HEK293T_bt.pt \
    --mlc mlc_HEK293T.pt \
    --seed ACATTTGCTTCTGACACAACTGTGTTCACTAGCAACCTCAAACAGACACC
```

Multi-cell universal or targeted optimization:

```bash
# universal (minimax across three cell lines)
python scripts/optimize_four_mode.py --mode universal \
    --pcm cellheaded_bt_pcm.pt --mlc mlc_HEK293T.pt

# targeted (HEK293T; alternatives: HepG2, T_cell)
python scripts/optimize_four_mode.py --mode targeted --target-cell HEK293T \
    --pcm cellheaded_bt_pcm.pt --mlc mlc_HEK293T.pt
```

The same components can be used directly in Python:

```python
import torch
from pcesto import (
    PairwiseComparisonModel, MultiLevelClassifier,
    AnchoredBeamSearchOptimizer,
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

pcm = PairwiseComparisonModel()
pcm.load_state_dict(torch.load("pcm_HEK293T_bt.pt",
                               map_location=device, weights_only=True))
pcm.to(device)

mlc = MultiLevelClassifier()
mlc.load_state_dict(torch.load("mlc_HEK293T.pt",
                               map_location=device, weights_only=True))
mlc.to(device)

optimizer = AnchoredBeamSearchOptimizer(pcm, mlc_model=mlc, device=device)
optimized, history = optimizer.optimize(seed_sequence)
```

## Scope of this release

This repository contains the **model backbone and optimization framework**
only: the encoder, the PCM/MLC/regression/cell-conditioned models, the
biological constraints, and the beam-search algorithms. Evaluation,
statistical testing, figure generation and the code that draws the quintile
seeds used in the paper are intentionally excluded. External predictors used
solely as independent evaluators (e.g. Optimus 5-Prime and mRNA-LM) are not
part of the PCESTO optimization backbone and are therefore not included.

## Data sources

PCESTO generates no new experimental data. The 50 nt 5′ UTR sequences and
their mean ribosome load (MRL) labels are taken from two public massively
parallel reporter assays (MPRAs):

- **HEK293T**: Sample *et al.* (2019), GEO accession **GSE114002**,
  https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE114002
- **HepG2 and T cell**: Castillo-Hair *et al.* (2024), GEO accession
  **GSE232927**,
  https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE232927

Sequences are kept when they consist of A, C, G and T only and carry an MRL
above zero; MRL outliers are removed per dataset with the Tukey rule (below
Q1 − 1.5×IQR or above Q3 + 1.5×IQR). This leaves
323,923 (HEK293T), 1,026,883 (HepG2) and 339,109 (T cell) sequences.

### Expected input format

Every training and optimization script reads a CSV with exactly two columns:

| column     | content                                                     |
|------------|-------------------------------------------------------------|
| `sequence` | 50 nt 5′ UTR, uppercase, DNA alphabet (T instead of U)        |
| `MRL`      | mean ribosome load in the scale of the source dataset; standardised internally with training-set statistics |

Rows whose `sequence` or `MRL` is missing are dropped on load. Sequences must
be exactly 50 nt, because the encoder takes a fixed-length one-hot input; the
loader does not resample or pad. The cleaning described above (positive MRL,
Tukey outlier removal) is applied before this point, so the raw files downloaded
from GEO have to be reduced to this two-column layout first. The resulting CSV
can live anywhere: every script takes the path explicitly through `--data`, for
example `--data data/HEK293T_preprocessed_data.csv`.

## Citation

If you use PCESTO, please cite the associated article. The source code is
available at https://github.com/xy-zhan/PCESTO.

## License

Released under the [MIT License](LICENSE).
