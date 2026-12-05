from __future__ import annotations
import json
from pathlib import Path
import numpy as np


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


def _tokenize_column(
    texts,
    tokenizer,
    max_length: int,
    *,
    add_special_tokens: bool = True,
) -> list[list[int]]:
    enc = tokenizer(
        [str(t) for t in texts],
        add_special_tokens=add_special_tokens,
        truncation=True,
        max_length=max_length,
        padding=False,
        return_attention_mask=False,
    )
    return [list(ids) for ids in enc["input_ids"]]


def encode_or_open_memmap(
    column_texts: list,
    memmap_dir: str | Path,
    tokenizer,
    max_length: int,
    *,
    column_names: list[str],
    labels: list[int] | np.ndarray | None = None,
    add_special_tokens: bool = True,
    pad_id: int | None = None,
    log=print,
) -> dict:
    # Reuse the memmap if the first column's tok file + meta exist; else encode.
    memmap_dir = Path(memmap_dir)
    encoded_file = memmap_dir / f"{column_names[0]}_tok_ids.int64.dat"
    if encoded_file.is_file() and (memmap_dir / "meta.json").is_file():
        log(f"encoded file exist -> {memmap_dir}")
        return open_token_memmap(memmap_dir)

    if len(column_texts) != len(column_names):
        raise ValueError("column_texts and column_names length mismatch")
    if pad_id is None:
        pad_id = tokenizer.pad_token_id
        if pad_id is None:
            pad_id = tokenizer.eos_token_id
    pad_id = int(pad_id)

    log(f"encoding -> {memmap_dir} (cols={column_names}, max_length={max_length})")
    columns = [
        _tokenize_column(texts, tokenizer, max_length, add_special_tokens=add_special_tokens)
        for texts in column_texts
    ]
    write_token_memmap(
        columns,
        labels,
        memmap_dir,
        pad_id=pad_id,
        max_length=max_length,
        column_names=column_names,
    )
    store = open_token_memmap(memmap_dir)
    log(f"encoded memmap -> {memmap_dir} (n={store['n']}, has_labels={store['has_labels']})")
    return store


def dataset_cache_dir(
    data_dir: str | Path,
    *,
    dataset_name: str,
    task_name: str | None = None,
    sequence_length: int | None = None,
) -> Path:
    data_dir = Path(data_dir)
    if task_name and sequence_length is not None:
        return data_dir / f"{task_name}_L{int(sequence_length)}"
    if task_name:
        return data_dir / task_name
    return data_dir / dataset_name.replace("/", "__")


def load_or_cache_dataset(
    data_dir: str | Path,
    *,
    dataset_name: str,
    task_name: str | None = None,
    sequence_length: int | None = None,
    COLAB: bool = False,
    **load_kwargs,
):
    from datasets import load_dataset, load_from_disk

    data_dir = Path(data_dir)
    cache = dataset_cache_dir(
        data_dir,
        dataset_name=dataset_name,
        task_name=task_name,
        sequence_length=sequence_length,
    )
    marker = cache / "dataset_dict.json"
    if marker.is_file():
        print(f"file already loaded -> {cache}")
        return load_from_disk(str(cache))

    if not COLAB:
        print(f"cache missing at {cache}; COLAB=False → skip download")
        return None

    print(f"downloading dataset -> {cache}")
    data_dir.mkdir(parents=True, exist_ok=True)
    kwargs = dict(load_kwargs)
    if task_name is not None:
        kwargs["task_name"] = task_name
    if sequence_length is not None:
        kwargs["sequence_length"] = int(sequence_length)
    kwargs.setdefault("trust_remote_code", True)
    ds = load_dataset(dataset_name, **kwargs)
    ds.save_to_disk(str(cache))
    print(f"saved dataset -> {cache}")
    return ds
