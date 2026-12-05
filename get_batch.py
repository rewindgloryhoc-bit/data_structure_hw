"""Encode → disk memmap → pinned staging → device batches.

Train: random batches with labels.
Eval: sequential batches with labels.
Test: sequential batches, labels=None.

columns: one stream (LLM) or many (e.g. ClinVar ref/alt).
n_seqs=1 keeps the legacy (ids, att, labels) return shape.
"""
from __future__ import annotations
import json
from pathlib import Path
from typing import Iterator
import numpy as np
import torch


def _pad_rows(rows: list[list[int]], pad_id: int, max_length: int):
    n = len(rows)
    ids = np.full((n, max_length), pad_id, dtype=np.int64)
    att = np.zeros((n, max_length), dtype=np.int64)
    for i, row in enumerate(rows):
        L = min(len(row), max_length)
        ids[i, :L] = row[:L]
        att[i, :L] = 1
    return ids, att


def write_token_memmap(
    columns: list[list[list[int]]],
    labels: list[int] | np.ndarray | None,
    memmap_dir: str | Path,
    *,
    pad_id: int,
    max_length: int,
    column_names: list[str] | None = None,
) -> Path:
    memmap_dir = Path(memmap_dir)
    memmap_dir.mkdir(parents=True, exist_ok=True)

    if not columns:
        raise ValueError("columns is empty")
    n_seqs = len(columns)
    if column_names is None:
        col_names = ["text"] if n_seqs == 1 else [f"seq{i}" for i in range(n_seqs)]
    else:
        col_names = [str(x) for x in column_names]

    n = len(columns[0])
    labels_arr = None if labels is None else np.asarray(labels, dtype=np.int64)
    for rows in columns:
        if len(rows) != n:
            raise ValueError(f"column length {len(rows)} != {n}")
    if labels_arr is not None and len(labels_arr) != n:
        raise ValueError(f"labels length {len(labels_arr)} != {n}")

    for name, rows in zip(col_names, columns):
        ids, att = _pad_rows(rows, pad_id, max_length)
        for fname, arr in (
            (f"{name}_tok_ids.int64.dat", ids),
            (f"{name}_tok_att.int64.dat", att),
        ):
            mm = np.memmap(memmap_dir / fname, dtype=arr.dtype, mode="w+", shape=arr.shape)
            mm[:] = arr
            mm.flush()
            del mm
        del ids, att

    if labels_arr is not None:
        mm = np.memmap(
            memmap_dir / "labels.int64.dat",
            dtype=np.int64,
            mode="w+",
            shape=labels_arr.shape,
        )
        mm[:] = labels_arr
        mm.flush()
        del mm

    meta = {
        "n": int(n),
        "max_length": int(max_length),
        "pad_id": int(pad_id),
        "has_labels": labels_arr is not None,
        "columns": col_names,
        "n_seqs": n_seqs,
    }
    (memmap_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    return memmap_dir


def open_token_memmap(memmap_dir: str | Path) -> dict:
    memmap_dir = Path(memmap_dir)
    meta = json.loads((memmap_dir / "meta.json").read_text())
    n = int(meta["n"])
    max_length = int(meta["max_length"])
    has_labels = bool(meta["has_labels"])
    col_names = list(meta["columns"]) if "columns" in meta else ["text"]

    seq_ids = []
    seq_att = []
    for col in col_names:
        seq_ids.append(
            np.memmap(
                memmap_dir / f"{col}_tok_ids.int64.dat",
                dtype=np.int64,
                mode="r",
                shape=(n, max_length),
            )
        )
        seq_att.append(
            np.memmap(
                memmap_dir / f"{col}_tok_att.int64.dat",
                dtype=np.int64,
                mode="r",
                shape=(n, max_length),
            )
        )

    store = {
        "columns": col_names,
        "n_seqs": len(col_names),
        "seq_ids": seq_ids,
        "seq_att": seq_att,
        # Legacy aliases for n_seqs=1 (base-llm-linear / old memmaps).
        "ids": seq_ids[0],
        "att": seq_att[0],
        "labels": None,
        "n": n,
        "max_length": max_length,
        "pad_id": int(meta["pad_id"]),
        "has_labels": has_labels,
        "memmap_dir": str(memmap_dir),
    }
    if has_labels:
        store["labels"] = np.memmap(
            memmap_dir / "labels.int64.dat", dtype=np.int64, mode="r", shape=(n,)
        )
    return store


class PinnedTokenBatcher:
    def __init__(
        self,
        batch_size: int,
        max_length: int,
        device: str | torch.device,
        *,
        n_seqs: int = 1,
    ):
        self.batch_size = int(batch_size)
        self.max_length = int(max_length)
        self.device = torch.device(device)
        self.n_seqs = int(n_seqs)
        if self.batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {self.batch_size}")
        if self.n_seqs < 1:
            raise ValueError(f"n_seqs must be >= 1, got {self.n_seqs}")

        use_pin = self.device.type == "cuda" and torch.cuda.is_available()
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("PinnedTokenBatcher device is cuda but CUDA is unavailable")

        def _host(shape):
            t = torch.empty(shape, dtype=torch.long)
            return t.pin_memory() if use_pin else t

        def _dev(shape):
            return torch.empty(shape, dtype=torch.long, device=self.device)

        b, L = self.batch_size, self.max_length
        self.host_ids = [_host((b, L)) for _ in range(self.n_seqs)]
        self.host_att = [_host((b, L)) for _ in range(self.n_seqs)]
        self.dev_ids = [_dev((b, L)) for _ in range(self.n_seqs)]
        self.dev_att = [_dev((b, L)) for _ in range(self.n_seqs)]
        self.host_labels = _host((b,))
        self.dev_labels = _dev((b,))
        self._non_blocking = use_pin

    def get_batch(self, store: dict, index: np.ndarray | list[int]):
        idx = np.asarray(index, dtype=np.int64)
        b = int(idx.shape[0])
        if b > self.batch_size:
            raise ValueError(f"batch {b} > capacity {self.batch_size}")

        seq_ids = store.get("seq_ids")
        seq_att = store.get("seq_att")
        if seq_ids is None or seq_att is None:
            seq_ids = [store["ids"]]
            seq_att = [store["att"]]
        if len(seq_ids) != self.n_seqs or len(seq_att) != self.n_seqs:
            raise ValueError(
                f"store n_seqs={len(seq_ids)} != batcher n_seqs={self.n_seqs}"
            )

        att_nps = [np.ascontiguousarray(seq_att[i][idx]) for i in range(self.n_seqs)]
        L = 1
        if b:
            L = max(int(a.sum(axis=1).max()) for a in att_nps)
            L = max(L, 1)

        out_seqs = []
        for i in range(self.n_seqs):
            ids_np = np.ascontiguousarray(seq_ids[i][idx])
            self.host_ids[i][:b, :L].copy_(torch.from_numpy(ids_np[:, :L]))
            self.host_att[i][:b, :L].copy_(torch.from_numpy(att_nps[i][:, :L]))
            self.dev_ids[i][:b, :L].copy_(
                self.host_ids[i][:b, :L], non_blocking=self._non_blocking
            )
            self.dev_att[i][:b, :L].copy_(
                self.host_att[i][:b, :L], non_blocking=self._non_blocking
            )
            out_seqs.append((self.dev_ids[i][:b, :L], self.dev_att[i][:b, :L]))

        labels_out = None
        if store.get("labels") is not None:
            lab_np = np.ascontiguousarray(store["labels"][idx])
            self.host_labels[:b].copy_(torch.from_numpy(lab_np))
            self.dev_labels[:b].copy_(
                self.host_labels[:b], non_blocking=self._non_blocking
            )
            labels_out = self.dev_labels[:b].clone()

        if self.n_seqs == 1:
            return out_seqs[0][0], out_seqs[0][1], labels_out
        return out_seqs, labels_out


def iter_random_batches(
    store: dict,
    batcher: PinnedTokenBatcher,
    batch_size: int,
    *,
    seed: int | None = None,
    indices: np.ndarray | list[int] | None = None,
) -> Iterator:
    """If indices is set (e.g. fold train_idx), sample those global rows only."""
    pool = (
        np.arange(store["n"], dtype=np.int64)
        if indices is None
        else np.asarray(indices, dtype=np.int64)
    )
    n = int(pool.shape[0])
    if n < batch_size:
        raise ValueError(f"need >= {batch_size} rows, got {n}")
    rng = np.random.default_rng(seed)
    while True:
        pick = rng.choice(n, size=batch_size, replace=False)
        yield batcher.get_batch(store, pool[pick])


def iter_sequential_batches(
    store: dict,
    batcher: PinnedTokenBatcher,
    batch_size: int,
    *,
    indices: np.ndarray | list[int] | None = None,
) -> Iterator:
    """If indices is set (e.g. fold val_idx), walk those global rows only."""
    pool = (
        np.arange(store["n"], dtype=np.int64)
        if indices is None
        else np.asarray(indices, dtype=np.int64)
    )
    n = int(pool.shape[0])
    for i in range(0, n, batch_size):
        yield batcher.get_batch(store, pool[i : i + batch_size])
