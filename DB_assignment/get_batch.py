
from __future__ import annotations
from typing import Iterator
import numpy as np
import torch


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


def iter_balanced_batches(
    store: dict,
    batcher: PinnedTokenBatcher,
    batch_size: int,
    *,
    seed: int | None = None,
    indices: np.ndarray | list[int] | None = None,
) -> Iterator:
    """Equal benign (label 0) and pathogenic (label 1) rows, without replacement."""
    if store.get("labels") is None:
        raise ValueError("balanced batches need store['labels']")
    if int(batch_size) % 2:
        raise ValueError(f"balanced batch_size must be even, got {batch_size}")
    half = int(batch_size) // 2
    pool = (
        np.arange(store["n"], dtype=np.int64)
        if indices is None
        else np.asarray(indices, dtype=np.int64)
    )
    lab = np.asarray(store["labels"])[pool]
    benign = pool[lab == 0]
    pathogenic = pool[lab == 1]
    if benign.shape[0] < half or pathogenic.shape[0] < half:
        raise ValueError(
            f"need >= {half} of each label, got benign={benign.shape[0]} "
            f"pathogenic={pathogenic.shape[0]}"
        )
    rng = np.random.default_rng(seed)
    while True:
        b_idx = rng.choice(benign.shape[0], size=half, replace=False)
        p_idx = rng.choice(pathogenic.shape[0], size=half, replace=False)
        pick = np.concatenate([benign[b_idx], pathogenic[p_idx]])
        rng.shuffle(pick)
        yield batcher.get_batch(store, pick)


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
