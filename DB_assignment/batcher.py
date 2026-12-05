"""ClinVar ref/alt DNA encode + chromosome folds.

Memmap I/O and batching come from get_batch (n_seqs=2).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from get_batch import open_token_memmap, write_token_memmap


def _tokenize_rows(texts, tokenizer, max_length: int, log=print, label: str = ""):
    rows: list[list[int]] = []
    n = len(texts)
    for i, text in enumerate(texts):
        tok = tokenizer(
            text,
            truncation=True,
            max_length=max_length,
            padding=False,
            return_attention_mask=False,
        )
        rows.append(list(tok["input_ids"]))
        if (i + 1) % 5000 == 0 or i + 1 == n:
            log(f"  tokenized {label}{i + 1}/{n}")
    return rows


def write_clinvar_pair_memmap(
    hf_split,
    tokenizer,
    max_length: int,
    memmap_dir: str | Path,
    log=print,
) -> Path:
    """Tokenize ref/alt; write one multi-column memmap via write_token_memmap."""
    memmap_dir = Path(memmap_dir)
    refs = list(hf_split["ref_forward_sequence"])
    alts = list(hf_split["alt_forward_sequence"])
    labels = np.asarray(hf_split["label"], dtype=np.int64)
    n = len(refs)
    if n == 0:
        raise ValueError("empty split")
    if len(alts) != n or labels.shape[0] != n:
        raise ValueError("ref/alt/label length mismatch")

    pad_id = int(tokenizer.pad_token_id)
    log(f"encoding clinvar memmap n={n} | max_length={max_length} -> {memmap_dir}")
    ref_rows = _tokenize_rows(refs, tokenizer, max_length, log=log, label="ref ")
    alt_rows = _tokenize_rows(alts, tokenizer, max_length, log=log, label="alt ")
    write_token_memmap(
        [ref_rows, alt_rows],
        labels,
        memmap_dir,
        pad_id=pad_id,
        max_length=max_length,
        column_names=["ref", "alt"],
    )
    return memmap_dir


def encode_or_open_clinvar_memmap(
    hf_split,
    tokenizer,
    max_length: int,
    memmap_dir: str | Path,
    log=print,
) -> dict:
    """Reuse memmap_dir if an encoded tok file exists; else encode then open."""
    memmap_dir = Path(memmap_dir)
    encoded_file = memmap_dir / "ref_tok_ids.int64.dat"
    if encoded_file.is_file() and (memmap_dir / "meta.json").is_file():
        log(f"encoded file exist -> {memmap_dir}")
        return open_token_memmap(memmap_dir)
    log(f"encoding -> {memmap_dir}")
    write_clinvar_pair_memmap(
        hf_split, tokenizer, max_length, memmap_dir, log=log
    )
    return open_token_memmap(memmap_dir)


def _chrom_sort_key(c):
    s = str(c)
    if s in ("X", "Y", "MT", "M"):
        return (1, s)
    try:
        return (0, int(s))
    except ValueError:
        return (2, s)


def make_chromosome_folds(
    chromosomes,
    n_folds: int = 10,
    seed: int = 42,
):
    chroms = np.asarray(chromosomes)
    if chroms.shape[0] == 0:
        raise ValueError("empty chromosomes")
    n_folds = int(n_folds)
    if n_folds < 2:
        raise ValueError(f"n_folds must be >= 2, got {n_folds}")

    uniq = sorted(set(chroms.tolist()), key=_chrom_sort_key)
    if len(uniq) < n_folds:
        raise ValueError(
            f"need >= {n_folds} chromosomes for {n_folds}-fold, got {len(uniq)}: {uniq}"
        )

    rng = np.random.default_rng(seed)
    order = list(uniq)
    rng.shuffle(order)
    chrom_to_fold = {c: i % n_folds for i, c in enumerate(order)}
    fold_id = np.array([chrom_to_fold[c] for c in chroms], dtype=np.int64)

    splits = []
    for k in range(n_folds):
        val_idx = np.where(fold_id == k)[0]
        train_idx = np.where(fold_id != k)[0]
        if val_idx.size == 0 or train_idx.size == 0:
            raise ValueError(f"fold {k} has empty train or val after chrom assignment")
        splits.append((train_idx, val_idx))
    return splits, chrom_to_fold
