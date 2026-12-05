
from __future__ import annotations

import gc
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import torch
import torch.nn.functional as F


@dataclass
class SeqLengthStats:
    seq_max: int
    seq_p50: int
    seq_p95: int
    n: int
    max_length_cap: int

    def as_dict(self):
        return asdict(self)


def _is_oom(err: BaseException) -> bool:
    if type(err).__name__ in ("OutOfMemoryError", "CUDAOutOfMemoryError"):
        return True
    return isinstance(err, RuntimeError) and "out of memory" in str(err).lower()


def _cuda_sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def clear_cuda(device: torch.device | str | None = None, log=None):
    gc.collect()
    if not torch.cuda.is_available():
        return
    try:
        _cuda_sync()
    except Exception:
        pass
    if device is None:
        torch.cuda.empty_cache()
    else:
        with torch.cuda.device(device):
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
    if log is not None:
        log("cleared CUDA cache")


def _release_cuda_module(*objs, device: torch.device | str | None = None, log=None):
    for obj in objs:
        if obj is None:
            continue
        if isinstance(obj, torch.optim.Optimizer):
            obj.state.clear()
            obj.zero_grad(set_to_none=True)
            continue
        if isinstance(obj, (list, tuple)):
            for p in obj:
                if torch.is_tensor(p):
                    p.grad = None
            continue
        if isinstance(obj, torch.nn.Module):
            for p in obj.parameters():
                p.grad = None
            try:
                obj.to("cpu")
            except Exception:
                pass
    gc.collect()
    clear_cuda(device, log=log)


def _patch_peft_torchao_compat(log=print):
    try:
        import peft.import_utils as iu
    except ImportError:
        return

    if getattr(iu, "_resource_accounting_torchao_patched", False):
        return

    _orig = iu.is_torchao_available
    _cached: list[bool | None] = [None]  # None = unknown yet

    def _safe_is_torchao_available():
        if _cached[0] is not None:
            return _cached[0]
        try:
            _cached[0] = bool(_orig())
        except ImportError as e:
            if "torchao" not in str(e).lower():
                raise
            log(f"peft/torchao compat: treating torchao as unavailable ({e})")
            _cached[0] = False
        return _cached[0]

    iu.is_torchao_available = _safe_is_torchao_available
    iu._resource_accounting_torchao_patched = True
    # Modules that already imported the symbol by name.
    for mod_name in ("peft.tuners.lora.torchao", "peft.tuners.lora.model"):
        try:
            mod = __import__(mod_name, fromlist=["*"])
            if hasattr(mod, "is_torchao_available"):
                mod.is_torchao_available = _safe_is_torchao_available
        except Exception:
            pass


def peak_allocated_mb(device: torch.device | str = "cuda:0") -> float:
    _cuda_sync()
    return torch.cuda.max_memory_allocated(device) / (1024**2)


def allocated_mb(device: torch.device | str = "cuda:0") -> float:
    _cuda_sync()
    return torch.cuda.memory_allocated(device) / (1024**2)


def measure_encoded_seq_lengths(
    model_path: str,
    data_path: str | Path,
    text_col: str,
    max_length: int = 2048,
    include_test: bool = True,
    log=print,
) -> SeqLengthStats:

    import numpy as np
    import pandas as pd
    from transformers import AutoTokenizer

    train_csv = Path(data_path)
    if train_csv.is_dir():
        train_csv = train_csv / "train.csv"
    if not train_csv.exists():
        raise FileNotFoundError(train_csv)
    frames = [pd.read_csv(train_csv)]
    if include_test:
        test_csv = train_csv.with_name("test.csv")
        if test_csv.exists():
            frames.append(pd.read_csv(test_csv))

    df = pd.concat(frames, ignore_index=True)
    if text_col not in df.columns:
        raise KeyError(f"{train_csv} missing '{text_col}' column")

    log(f"encoding {len(df)} texts with tokenizer from {model_path} (max_length={max_length})")
    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    enc = tok(
        df[text_col].astype(str).tolist(),
        add_special_tokens=True,
        truncation=True,
        max_length=max_length,
    )
    lengths = np.asarray([len(x) for x in enc["input_ids"]], dtype=np.int64)
    stats = SeqLengthStats(
        seq_max=int(lengths.max()) if len(lengths) else 0,
        seq_p50=int(np.percentile(lengths, 50)) if len(lengths) else 0,
        seq_p95=int(np.percentile(lengths, 95)) if len(lengths) else 0,
        n=int(len(lengths)),
        max_length_cap=max_length,
    )
    log(
        f"seq lengths | n={stats.n} max={stats.seq_max} "
        f"p50={stats.seq_p50} p95={stats.seq_p95} (cap={max_length})"
    )
    return stats


def make_fake_batch(
    batch_size: int = 18,
    seq_len: int = 512,
    vocab_size: int = 151936,
    device: torch.device | str = "cuda:0",
):
    device = torch.device(device)
    ids = torch.randint(0, vocab_size, (batch_size, seq_len), device=device)
    att = torch.ones(batch_size, seq_len, dtype=torch.long, device=device)
    labels = torch.arange(batch_size, device=device) % 18
    return ids, att, labels


def _mean_pool(h: torch.Tensor, att: torch.Tensor) -> torch.Tensor:
    m = att.unsqueeze(-1).to(dtype=h.dtype)
    return (h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1e-6)


def _extract_emb(model, ids, att, extract_layers: Sequence[int]):
    out = model(
        input_ids=ids,
        attention_mask=att,
        output_hidden_states=True,
        use_cache=False,
    )
    pooled = [_mean_pool(out.hidden_states[i + 1], att) for i in extract_layers]
    return torch.cat(pooled, dim=-1)


def _attach_lora(
    model,
    extract_layers: Sequence[int],
    r: int = 16,
    lora_alpha: int = 32,
    log=print,
):
    _patch_peft_torchao_compat(log=log)
    from peft import LoraConfig, get_peft_model, TaskType

    for p in model.parameters():
        p.requires_grad = False
    lora_layers = list(range(0, max(extract_layers) + 1))
    cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=r,
        lora_alpha=lora_alpha,
        lora_dropout=0.0,
        bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        layers_to_transform=lora_layers,
    )
    return get_peft_model(model, cfg)


def solve_linear_quad(
    s1: float, m1: float, s2: float, m2: float, batch_size: float
) -> tuple[float, float]:
    if s1 == s2:
        raise ValueError("seq_len_1 and seq_len_2 must differ")
    if batch_size <= 0:
        raise ValueError("batch_size must be > 0")
    b = float(batch_size)
    ratio = s2 / s1
    c_quad = (m2 - m1 * ratio) / (b * (s2**2 - s1**2 * ratio))
    c_linear = (m1 - c_quad * b * s1**2) / (b * s1)
    return float(c_linear), float(c_quad)


def _enable_gradient_checkpointing(model, log=print) -> bool:
    model.config.use_cache = False
    try:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    except TypeError:
        model.gradient_checkpointing_enable()
    # Frozen backbone + LoRA needs an input grad path into checkpointed blocks.
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    log("gradient checkpointing enabled (decoder layers: attn+MLP recomputed)")
    return True


def calibrate_peak_vram(
    model_path: str,
    data_path: str | Path,
    text_col: str,
    batch_size: int = 18,
    max_length: int = 2048,
    extract_layers: Sequence[int] = (3, 6, 9),
    device: str = "cuda:0",
    dtype: torch.dtype = torch.bfloat16,
    attn_impl: str = "sdpa",
    with_lora: bool = True,
    lora_r: int = 16,
    lora_alpha: int = 32,
    gradient_checkpointing: bool = True,
    safety: float = 0.6,
    log=print,
) -> dict:

    if not torch.cuda.is_available():
        raise RuntimeError("calibrate_peak_vram requires CUDA")

    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    _patch_peft_torchao_compat(log=log)

    # Tokenizer-only encode → dataset length stats (before loading the backbone).
    seq_stats = measure_encoded_seq_lengths(
        model_path=model_path,
        data_path=data_path,
        text_col=text_col,
        max_length=max_length,
        log=log,
    )
    seq_max = max(2, seq_stats.seq_max)
    seq_len_2 = max(2, seq_stats.seq_p95)
    seq_len_1 = max(1, seq_stats.seq_p50)
    if seq_len_1 >= seq_len_2:
        seq_len_1 = max(1, seq_len_2 - 1)
    log(
        f"probe seq lens from data: S1={seq_len_1} (p50) S2={seq_len_2} (p95) "
        f"seq_max={seq_max}"
    )

    device_t = torch.device(device)
    extract_layers = tuple(extract_layers)
    model = head = optimizer = params = None

    try:
        log(f"loading model from {model_path} on {device} dtype={dtype} attn={attn_impl}")
        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        pad_id = tokenizer.pad_token_id

        cfg = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
        vocab = int(getattr(cfg, "vocab_size", 151936))

        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=dtype,
            attn_implementation=attn_impl,
            trust_remote_code=True,
        )
        model.config.use_cache = False
        model.config.pad_token_id = pad_id
        if with_lora:
            model = _attach_lora(
                model, extract_layers, r=lora_r, lora_alpha=lora_alpha, log=log
            )
        model.to(device_t)
        model.train(with_lora)
        if gradient_checkpointing:
            _enable_gradient_checkpointing(model, log=log)

        in_dim = int(cfg.hidden_size) * len(extract_layers)
        head = torch.nn.Linear(in_dim, 18).to(device=device_t, dtype=torch.float32)
        params = [p for p in list(model.parameters()) + list(head.parameters()) if p.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=1e-4) if params else None

        # Baseline = weights + grad buffers only (fake grads; no data, no step).
        total_mem = torch.cuda.get_device_properties(device_t).total_memory / (1024**2)
        for p in params:
            p.grad = torch.zeros_like(p)
        clear_cuda(device_t)
        baseline = allocated_mb(device_t)
        log(f"baseline (weights+grads) = {baseline:.1f} MB | GPU total ≈ {total_mem:.1f} MB")

        if optimizer is not None:
            optimizer.step()
            optimizer.zero_grad(set_to_none=False)
            for p in params:
                if p.grad is None:
                    p.grad = torch.zeros_like(p)
            clear_cuda(device_t)
        residency = allocated_mb(device_t)
        free_after_residency = max(0.0, total_mem - residency)
        log(
            f"residency (weights+grads+opt) = {residency:.1f} MB | "
            f"free ≈ {free_after_residency:.1f} MB"
        )

        def _probe_act_train(seq_len: int) -> float:
            ids = att = labels = emb = logits = loss = None
            try:
                ids, att, labels = make_fake_batch(
                    batch_size=batch_size, seq_len=seq_len, vocab_size=vocab, device=device_t
                )
                if optimizer is not None:
                    optimizer.zero_grad(set_to_none=False)
                clear_cuda(device_t)  # reset peak counter only; live tensors stay
                with torch.autocast("cuda", dtype=dtype):
                    emb = _extract_emb(model, ids, att, extract_layers)
                    logits = head(emb.float())
                    loss = F.cross_entropy(logits, labels)
                loss.backward()
                if optimizer is not None:
                    optimizer.step()
                train_peak = peak_allocated_mb(device_t)
                act = max(0.0, train_peak - residency)
                log(f"S={seq_len}: train_peak={train_peak:.1f} MB  act_train={act:.1f} MB")
                return act
            except Exception as e:
                if _is_oom(e):
                    log(f"OOM during probe S={seq_len}, B={batch_size}: {e}")
                raise
            finally:
                del ids, att, labels, emb, logits, loss
                clear_cuda(device_t)

        m1 = _probe_act_train(seq_len_1)
        m2 = _probe_act_train(seq_len_2)

        c_linear, c_quad = solve_linear_quad(seq_len_1, m1, seq_len_2, m2, batch_size)
        b = float(batch_size)

        headroom_mb = free_after_residency * safety
        s = float(seq_max)
        mb_per_batch = c_linear * s + c_quad * s * s
        if mb_per_batch > 0:
            suggested_batch = max(1, int(headroom_mb // mb_per_batch))
        else:
            suggested_batch = 1
            log("warn: mb_per_batch<=0; defaulting suggested_batch_size=1")
        suggested_bs2 = float(suggested_batch * seq_max * seq_max)
        log(f"headroom ≈ {headroom_mb:.1f} MB (free_after_residency×{safety})")
        log(
            f"at seq_max={seq_max}: mb/batch≈{mb_per_batch:.3f} → "
            f"suggested_batch_size={suggested_batch}  "
            f"(B*S^2 budget≈{suggested_bs2:,.0f})"
        )

        return {
            "baseline_mb": baseline,
            "free_after_baseline_mb": free_after_residency,
            "seq_max": seq_max,
            "seq_len_1": seq_len_1,
            "seq_len_2": seq_len_2,
            "act_train_1_mb": m1,
            "act_train_2_mb": m2,
            "c_linear_mb": c_linear,  # M ≈ c_linear * B * S + c_quad * B * S^2
            "c_quad_mb": c_quad,
            "act_attn_1_mb": c_quad * b * seq_len_1 * seq_len_1,
            "act_attn_2_mb": c_quad * b * seq_len_2 * seq_len_2,
            "act_linear_1_mb": c_linear * b * seq_len_1,
            "act_linear_2_mb": c_linear * b * seq_len_2,
            "suggested_attn_budget_BS2": float(suggested_bs2),
            "suggested_batch_size": suggested_batch,
            "batch_size": batch_size,
            "extract_layers": extract_layers,
            "device": str(device_t),
            "dtype": str(dtype).replace("torch.", ""),
            "attn_impl": attn_impl,
            "gradient_checkpointing": bool(gradient_checkpointing),
        }
    except Exception as e:
        if _is_oom(e):
            log(f"OOM in calibrate_peak_vram: {e}")
        raise
    finally:
        # params kept model weights alive after del model — clear those too.
        _release_cuda_module(optimizer, params, model, head, device=device_t, log=log)
        model = head = optimizer = params = None
        clear_cuda(device_t, log=log)





if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Two-point peak VRAM / attn budget on 1 GPU")
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--data-path", required=True, help="train.csv or data dir containing it")
    ap.add_argument("--text-col", required=True, help="CSV column to tokenize")
    ap.add_argument("--batch-size", type=int, default=18)
    ap.add_argument("--max-length", type=int, default=2048)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--no-lora", action="store_true")
    ap.add_argument(
        "--no-gradient-checkpointing",
        action="store_true",
        help="Disable decoder-layer gradient checkpointing (attn+MLP)",
    )
    ap.add_argument("--safety", type=float, default=0.6)
    ap.add_argument("--lengths-only", action="store_true", help="Only tokenize and print seq stats")
    args = ap.parse_args()

    if args.lengths_only:
        print(
            measure_encoded_seq_lengths(
                model_path=args.model_path,
                data_path=args.data_path,
                text_col=args.text_col,
                max_length=args.max_length,
            ).as_dict()
        )
    else:
        rep = calibrate_peak_vram(
            model_path=args.model_path,
            data_path=args.data_path,
            text_col=args.text_col,
            batch_size=args.batch_size,
            max_length=args.max_length,
            device=args.device,
            with_lora=not args.no_lora,
            gradient_checkpointing=not args.no_gradient_checkpointing,
            safety=args.safety,
        )
        print(rep)
