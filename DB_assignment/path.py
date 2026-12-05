"""Paths and defaults for Nucleotide Transformer ClinVar fine-tune.

LOCAL is True when this package lives under kaggle_competitions/; else Colab.
All sibling imports (batcher, experiment_tracker, …) resolve from ROOT.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
LOCAL = "kaggle_competitions" in ROOT.parts

if LOCAL:
    OUTPUT_DIR = ROOT / "outputs"
else:
    # Colab: prefer Drive if mounted, else /content.
    _drive_root = Path("/content/drive/MyDrive")
    OUTPUT_DIR = (
        (_drive_root / "DB_assignment_outputs")
        if _drive_root.exists()
        else Path("/content/DB_assignment_outputs")
    )

ENCODE_DIR = OUTPUT_DIR / "encoded"
CKPT_DIR = OUTPUT_DIR / "checkpoints"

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
