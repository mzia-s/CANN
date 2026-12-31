#!/usr/bin/env python3
"""
config.py -- CANN settings.

Everything that differs between runs is read from environment variables, so the
same code serves every collection and every feature variant. The launcher
(run_5CV.sh) exports them; on a dev node they can be exported by hand.

  CANN_COLLECTION   Yau2020 | Yau2022 | NCBI2024 | NCBI2024All        (default Yau2022)
  CANN_VARIANT      main | scale4 | density | hidim | frequency        (default main)
  CANN_RUN_KIND     standard | ensemble                               (default standard)
  CANN_SEEDS        "1-30", "1-10" or "1,2,3"                          (default 1-30)
  CANN_REVISION_ROOT  working root for features and results           (default ./CANN)
  CANN_NCBI_DIR       directory with the collection CSV and FASTA     (default ./datasets)
  CANN_RUN_NAME       results folder name under <root>/results   (default 5CV_<collection>_<variant>[_ensemble])
  CANN_CSV_PATH, CANN_FASTA_PATH, CANN_PSRT_BASE, CANN_KMER_COUNT_ROOT, CANN_RESULT_DIR,
  CANN_FILTRATION_POSITIONS   explicit overrides, rarely needed.
  CANN_MAX_EPOCHS   smoke tests only: caps both encoders' epochs (for example 1);
                    unset for every real run.
  CANN_REMOVE_DUPLICATE_SEQUENCES   "1" drops a genome whose sequence equals another
                    genome's in the same family. Default "0": every CSV accession with a
                    FASTA record is kept, the genome lists CAKR used.

Feature trees (written by cann_features.py / run_features.sh):
  <root>/features/<variant>/<collection>_features/output_psrt/all_features/k{3,4,5}/<acc>_facet0.npy
  <root>/features/<variant>/<collection>_features/output_kmer/kmer_counts/{k}/<acc>.npy
The main tree holds the paper's two filtration values (0 and 4^k); scale4, density
and hidim hold four values per k-mer; frequency holds k-mer counts for k = 3..7.

Model and training settings below are those of the manuscript.
"""

import os
from pathlib import Path


def _env(name, default):
    value = os.environ.get(name)
    if value is None or value.strip() == "":
        return default
    return value.strip()


def _parse_seeds(text):
    seeds = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            low, high = part.split("-", 1)
            seeds.extend(range(int(low), int(high) + 1))
        else:
            seeds.append(int(part))
    if not seeds:
        raise ValueError(f"CANN_SEEDS gives no seeds: {text!r}")
    return seeds


# ============================================================
# 1. RUN IDENTITY (from the environment)
# ============================================================

COLLECTION = _env("CANN_COLLECTION", "Yau2022")
VARIANT = _env("CANN_VARIANT", "main")
RUN_KIND = _env("CANN_RUN_KIND", "standard")

COLLECTION_FILE_STEMS = {
    "Yau2020": "Yau2020_record_processed",
    "Yau2022": "Yau2022_record_processed",
    "NCBI2024": "NCBI_record_valid_nucleotide",
    "NCBI2024All": "NCBI_record_valid_count",
    "NCBI2026": "NCBI2026_record_valid_nucleotide",
    "NCBI2026All": "NCBI2026All_record_valid_count",
}

KNOWN_VARIANTS = ("main", "scale4", "density", "hidim", "frequency")

if COLLECTION not in COLLECTION_FILE_STEMS:
    raise ValueError(
        f"CANN_COLLECTION={COLLECTION!r} is not one of {sorted(COLLECTION_FILE_STEMS)}"
    )
if VARIANT not in KNOWN_VARIANTS:
    raise ValueError(f"CANN_VARIANT={VARIANT!r} is not one of {KNOWN_VARIANTS}")
if RUN_KIND not in ("standard", "ensemble"):
    raise ValueError(f"CANN_RUN_KIND={RUN_KIND!r} must be 'standard' or 'ensemble'")

# ============================================================
# 2. PATHS
# ============================================================

REVISION_ROOT = Path(_env("CANN_REVISION_ROOT", "./CANN"))
NCBI_DIR = Path(_env("CANN_NCBI_DIR", "./datasets"))
BASE_DIR = NCBI_DIR  # alias used by some scripts

_stem = COLLECTION_FILE_STEMS[COLLECTION]
CSV_PATH = Path(_env("CANN_CSV_PATH", NCBI_DIR / f"{_stem}.csv"))
FASTA_PATH = Path(_env("CANN_FASTA_PATH", NCBI_DIR / f"{_stem}.fasta"))

FEATURES_ROOT = REVISION_ROOT / "features"
PSRT_BASE = Path(_env("CANN_PSRT_BASE", FEATURES_ROOT / VARIANT / f"{COLLECTION}_features"))
KMER_COUNT_ROOT = Path(_env("CANN_KMER_COUNT_ROOT", PSRT_BASE / "output_kmer" / "kmer_counts"))

RUN_NAME = _env(
    "CANN_RUN_NAME",
    f"5CV_{COLLECTION}_{VARIANT}" + ("_ensemble" if RUN_KIND == "ensemble" else ""),
)
RESULT_DIR = Path(_env("CANN_RESULT_DIR", REVISION_ROOT / "results" / RUN_NAME))

# ============================================================
# 3. REPEATED 5-FOLD CV SETTINGS
# ============================================================

CV_SEEDS = _parse_seeds(_env("CANN_SEEDS", "1-30"))

NUMBER_OF_FOLDS = 5

VALIDATION_FRACTION_OF_DEVELOPMENT = 0.125

MINIMUM_FAMILY_SIZE = 15

# Genome lists: keep every CSV accession with a FASTA record (the lists CAKR and the
# other compared methods used). "1" removes exact duplicate sequences within a family.
REMOVE_DUPLICATE_SEQUENCES = _env("CANN_REMOVE_DUPLICATE_SEQUENCES", "0") == "1"

# ============================================================
# 4. FEATURE REPRESENTATION (depends on the variant)
# ============================================================

if VARIANT == "frequency":
    # k-mer frequencies alone, k = 3 to 7, no facet block.
    FACET_K_VALUES = []
    KMER_K_VALUES = [3, 4, 5, 6, 7]
    INPUT_SPECS = [("kmer", k) for k in KMER_K_VALUES]
    _default_positions = 2
else:
    FACET_K_VALUES = [3, 4, 5]
    KMER_K_VALUES = [6, 7]
    INPUT_SPECS = [("facet", 3), ("facet", 4), ("facet", 5), ("kmer", 6), ("kmer", 7)]
    _default_positions = 4 if VARIANT in ("scale4", "density", "hidim") else 2

FACET_FEATURE_NAME = "facet0"

NUMBER_OF_FILTRATION_POSITIONS = int(_env("CANN_FILTRATION_POSITIONS", _default_positions))

FEATURE_SET_DESCRIPTION = {
    "main": "facet k=3,4,5 at filtration values 0 and 4^k + k-mer frequencies k=6,7",
    "scale4": "facet k=3,4,5 at 0, 4^(k-1), 4^k, 4^(k+1) + k-mer frequencies k=6,7",
    "density": "facet k=3,4,5 at 0 and 0.5, 1, 2 x mean gap + k-mer frequencies k=6,7",
    "hidim": "facet k=3,4,5: F0(0), F0(4^k), F1(4^k), F>=2(4^k) + k-mer frequencies k=6,7",
    "frequency": "k-mer frequencies k=3,4,5,6,7 only (no facet block)",
}[VARIANT]

# ============================================================
# 5. FIXED CONSENSUS
# ============================================================

CNN_CONSENSUS_WEIGHT = 0.50

TRANSFORMER_CONSENSUS_WEIGHT = 0.50

# ============================================================
# 6. CNN SETTINGS
# ============================================================

CNN_ENCODER_DIMENSION = 128

CNN_MAXIMUM_EPOCHS = 60

CNN_LEARNING_RATE = 0.0005

CNN_WEIGHT_DECAY = 0.0001

CNN_BRANCH_DROPOUT = 0.10

# ============================================================
# 7. TRANSFORMER SETTINGS
# ============================================================

TRANSFORMER_DIMENSION = 128

TRANSFORMER_LAYERS = 2

TRANSFORMER_HEADS = 4

TRANSFORMER_DROPOUT = 0.10

TRANSFORMER_MAXIMUM_EPOCHS = 60

TRANSFORMER_LEARNING_RATE = 0.0005

TRANSFORMER_WEIGHT_DECAY = 0.0001

# Smoke tests only (CANN_MAX_EPOCHS=1): never set for a real run.
MAX_EPOCHS_OVERRIDE = _env("CANN_MAX_EPOCHS", "")
if MAX_EPOCHS_OVERRIDE:
    CNN_MAXIMUM_EPOCHS = int(MAX_EPOCHS_OVERRIDE)
    TRANSFORMER_MAXIMUM_EPOCHS = int(MAX_EPOCHS_OVERRIDE)

# ============================================================
# 8. REPRESENTATION LEARNING
# ============================================================

PROJECTION_DIMENSION = 128

CONTRASTIVE_WEIGHT = 0.10

CONTRASTIVE_TEMPERATURE = 0.07

# ============================================================
# 9. OPTIMIZATION
# ============================================================

GRADIENT_CLIP_NORM = 5.0

EARLY_STOPPING_PATIENCE = 10

SCHEDULER_PATIENCE = 3

SCHEDULER_FACTOR = 0.5

MINIMUM_LEARNING_RATE = 1e-6

CHECKPOINT_TOLERANCE = 1e-8

# ============================================================
# 10. BALANCED BATCH SETTINGS
# ============================================================

MAX_FAMILIES_PER_BATCH = 16

GENOMES_PER_FAMILY = 4

EVALUATION_BATCH_SIZE = 128

NUM_WORKERS = 0

# ============================================================
# 11. CHECKPOINT SELECTION
# ============================================================

PRIMARY_SELECTION_METHOD = "Encoder + Cosine 1-NN"

# ============================================================
# 12. FINAL METHODS
# ============================================================

STANDARD_METHODS = [
    "CNN 1-NN",
    "CNN 5-NN",
    "Transformer 1-NN",
    "Transformer 5-NN",
    "Consensus 1-NN",
    "Consensus 5-NN",
]

# Two same-type encoders per fold against the CNN + Transformer fusion.
ENSEMBLE_METHODS = STANDARD_METHODS + [
    "CNN pair 1-NN",
    "CNN pair 5-NN",
    "Transformer pair 1-NN",
    "Transformer pair 5-NN",
    "All four 1-NN",
    "All four 5-NN",
]

METHODS = ENSEMBLE_METHODS if RUN_KIND == "ensemble" else STANDARD_METHODS

METRIC_NAMES = [
    "ACC",
    "BA",
    "F1",
    "Recall",
    "Precision",
]


def describe():
    """One block of text with the settings of this run, for the seed logs."""
    return "\n".join([
        f"Collection      : {COLLECTION}",
        f"Variant         : {VARIANT} ({FEATURE_SET_DESCRIPTION})",
        f"Run kind        : {RUN_KIND}",
        f"Seeds           : {CV_SEEDS[0]}..{CV_SEEDS[-1]} ({len(CV_SEEDS)})",
        f"CSV             : {CSV_PATH}",
        f"FASTA           : {FASTA_PATH}",
        f"Facet tree      : {PSRT_BASE}",
        f"K-mer counts    : {KMER_COUNT_ROOT}",
        f"Results         : {RESULT_DIR}",
        f"Filtration cols : {NUMBER_OF_FILTRATION_POSITIONS}",
        f"Duplicate seqs  : {'removed' if REMOVE_DUPLICATE_SEQUENCES else 'kept (CAKR lists)'}",
        f"Input specs     : {INPUT_SPECS}",
        f"Methods         : {METHODS}",
        f"Max epochs      : CNN {CNN_MAXIMUM_EPOCHS}, Transformer {TRANSFORMER_MAXIMUM_EPOCHS}"
        + ("   <-- SMOKE TEST SETTING, NOT A REAL RUN" if MAX_EPOCHS_OVERRIDE else ""),
    ])
