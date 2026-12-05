"""Paths and defaults for Nucleotide Transformer ClinVar fine-tune.

ROOT = this package (DB_assignment/), local or Colab clone.
data / encoded / checkpoints live under ROOT.
outputs/ is MLflow tracking only.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
LOCAL = not (Path("/content").exists() or Path("/kaggle").exists())

DATADIR = ROOT / "data"
ENCODE_DIR = ROOT / "encoded"
CKPT_DIR = ROOT / "checkpoints"
OUTPUT_DIR = ROOT / "outputs"  # mlruns only

MODEL_NAME = "InstaDeepAI/nucleotide-transformer-v2-50m-multi-species"
TASK_NAME = "variant_effect_pathogenic_clinvar"
DATASET_NAME = "InstaDeepAI/genomics-long-range-benchmark"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def ensure_import_path() -> Path:
    """Put DB_assignment on sys.path so sibling modules import cleanly."""
    root = str(ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)
    return ROOT
