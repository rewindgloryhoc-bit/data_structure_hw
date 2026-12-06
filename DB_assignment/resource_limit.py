"""Peak-VRAM calibration for NT ClinVar (ref+alt) — same idea as resource_accounting.

Two-point probe at (S1, S2) → fit
  act ≈ c_linear * B * S + c_quad * B * S^2
then suggest batch size at target seq_max from free headroom.
"""
from __future__ import annotations
import argparse
import torch
import torch.nn.functional as F

import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from path_helper import MODEL_HANDLE, ensure_import_path

ensure_import_path(_HERE)

from resource_accounting import (  # noqa: E402
    _is_oom,
    _release_cuda_module,
    allocated_mb,
    clear_cuda,
    peak_allocated_mb,
    solve_linear_quad,
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_NAME = MODEL_HANDLE["nucleotide-transformer"][0]


def make_fake_pair_batch(
    batch_size: int,
    seq_len: int,
    vocab_size: int,
    device: torch.device | str,
):
    device = torch.device(device)
    ref_ids = torch.randint(0, vocab_size, (batch_size, seq_len), device=device)
    alt_ids = torch.randint(0, vocab_size, (batch_size, seq_len), device=device)
    ref_att = torch.ones(batch_size, seq_len, dtype=torch.long, device=device)
    alt_att = torch.ones(batch_size, seq_len, dtype=torch.long, device=device)
    labels = torch.randint(0, 2, (batch_size,), device=device)
    return ref_ids, ref_att, alt_ids, alt_att, labels


def _build_probe(
    model_name: str,
    device: str,
    *,
    LORA: bool,
    lora_r: int,
    lora_alpha: int,
    lora_dropout: float,
    log=print,
):
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForMaskedLM, AutoTokenizer

    log(f"loading {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    backbone = AutoModelForMaskedLM.from_pretrained(model_name, trust_remote_code=True)
    hidden = int(backbone.config.hidden_size)
    vocab = int(backbone.config.vocab_size)
    max_length = int(tokenizer.model_max_length)

    for p in backbone.parameters():
        p.requires_grad = False
    if LORA:
        cfg = LoraConfig(
            r=int(lora_r),
            lora_alpha=int(lora_alpha),
            lora_dropout=float(lora_dropout),
            target_modules=["query", "value"],
            bias="none",
        )
        backbone = get_peft_model(backbone, cfg)
        for n, p in backbone.named_parameters():
            p.requires_grad = "lora_" in n

    device_t = torch.device(device)
    backbone = backbone.to(device_t)
    head = torch.nn.Linear(2 * hidden, 2).to(device_t)
    torch.nn.init.zeros_(head.weight)
    torch.nn.init.zeros_(head.bias)
    return tokenizer, backbone, head, vocab, max_length, hidden, device_t


def _mean_pool(h, att):
    m = att.unsqueeze(-1).to(dtype=h.dtype)
    return (h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)


def _forward_train_step(
    backbone,
    head,
    ref_ids,
    ref_att,
    alt_ids,
    alt_att,
    labels,
    *,
    LORA: bool,
    JE_reg: bool,
    je_weight: float,
    optimizer,
):
    ctx = torch.enable_grad() if LORA else torch.no_grad()

    def _encode(ids, att):
        with ctx:
            out = backbone(
                input_ids=ids,
                attention_mask=att,
                output_hidden_states=True,
            )
            h = out.hidden_states[-1]
            if not LORA:
                h = h.detach()
        return _mean_pool(h, att)

    ref_emb = _encode(ref_ids, ref_att)
    alt_emb = _encode(alt_ids, alt_att)
    logits = head(torch.cat([ref_emb, alt_emb], dim=-1))
    ce = F.cross_entropy(logits, labels)
    loss = ce
    if JE_reg:
        loss = ce + float(je_weight) * F.mse_loss(ref_emb.float(), alt_emb.float())
    loss.backward()
    if optimizer is not None:
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    return float(loss.detach())


def calibrate_peak_vram(
    model_name: str = MODEL_NAME,
    device: str = DEVICE,
    batch_size: int = 4,
    seq_max: int | None = None,
    seq_len_1: int | None = None,
    seq_len_2: int | None = None,
    LORA: bool = False,
    lora_r: int = 8,
    lora_alpha: int = 16,
    lora_dropout: float = 0.05,
    JE_reg: bool = False,
    je_weight: float = 1.0,
    safety: float = 0.6,
    log=print,
) -> dict:
    """Two-point act-train fit → c_linear, c_quad → suggested_batch_size at seq_max."""
    if not torch.cuda.is_available():
        raise RuntimeError("calibrate_peak_vram requires CUDA")

    backbone = head = optimizer = params = None
    device_t = torch.device(device)
    try:
        _, backbone, head, vocab, max_length, hidden, device_t = _build_probe(
            model_name,
            device,
            LORA=LORA,
            lora_r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            log=log,
        )
        # Default token lengths: ~2048bp → ~344 NT tokens.
        if seq_max is None:
            seq_max = min(344, max_length)
        seq_max = int(seq_max)
        if seq_len_2 is None:
            seq_len_2 = max(2, int(0.95 * seq_max))
        if seq_len_1 is None:
            seq_len_1 = max(1, int(0.50 * seq_max))
        seq_len_1, seq_len_2 = int(seq_len_1), int(seq_len_2)
        if seq_len_1 >= seq_len_2:
            seq_len_1 = max(1, seq_len_2 - 1)
        log(f"probe seq lens: S1={seq_len_1} S2={seq_len_2} seq_max={seq_max}")

        params = [
            p for p in list(backbone.parameters()) + list(head.parameters()) if p.requires_grad
        ]
        optimizer = torch.optim.AdamW(params, lr=1e-3) if params else None

        # Baseline = weights + grad buffers (fake grads; no data).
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
            ref_ids = ref_att = alt_ids = alt_att = labels = None
            try:
                ref_ids, ref_att, alt_ids, alt_att, labels = make_fake_pair_batch(
                    batch_size, seq_len, vocab, device_t
                )
                if optimizer is not None:
                    optimizer.zero_grad(set_to_none=False)
                clear_cuda(device_t)
                _forward_train_step(
                    backbone,
                    head,
                    ref_ids,
                    ref_att,
                    alt_ids,
                    alt_att,
                    labels,
                    LORA=LORA,
                    JE_reg=JE_reg,
                    je_weight=je_weight,
                    optimizer=optimizer,
                )
                train_peak = peak_allocated_mb(device_t)
                act = max(0.0, train_peak - residency)
                log(f"S={seq_len}: train_peak={train_peak:.1f} MB  act_train={act:.1f} MB")
                return act
            except Exception as e:
                if _is_oom(e):
                    log(f"OOM during probe S={seq_len}, B={batch_size}: {e}")
                raise
            finally:
                del ref_ids, ref_att, alt_ids, alt_att, labels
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
            f"c_linear={c_linear:.6f} c_quad={c_quad:.6f} | "
            f"at seq_max={seq_max}: mb/batch≈{mb_per_batch:.3f} → "
            f"suggested_batch_size={suggested_batch}"
        )

        return {
            "baseline_mb": baseline,
            "residency_mb": residency,
            "free_after_residency_mb": free_after_residency,
            "seq_max": seq_max,
            "seq_len_1": seq_len_1,
            "seq_len_2": seq_len_2,
            "act_train_1_mb": m1,
            "act_train_2_mb": m2,
            "c_linear_mb": c_linear,
            "c_quad_mb": c_quad,
            "act_attn_1_mb": c_quad * b * seq_len_1 * seq_len_1,
            "act_attn_2_mb": c_quad * b * seq_len_2 * seq_len_2,
            "act_linear_1_mb": c_linear * b * seq_len_1,
            "act_linear_2_mb": c_linear * b * seq_len_2,
            "suggested_attn_budget_BS2": suggested_bs2,
            "suggested_batch_size": suggested_batch,
            "batch_size": batch_size,
            "hidden": hidden,
            "device": str(device_t),
            "LORA": LORA,
            "JE_reg": JE_reg,
        }
    except Exception as e:
        if _is_oom(e):
            log(f"OOM in calibrate_peak_vram: {e}")
        raise
    finally:
        _release_cuda_module(optimizer, params, backbone, head, device=device_t, log=log)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description="NT ClinVar two-point VRAM fit → suggested batch size"
    )
    ap.add_argument("--model-name", default=MODEL_NAME)
    ap.add_argument("--device", default=DEVICE)
    ap.add_argument("--batch-size", type=int, default=4, help="probe batch size B")
    ap.add_argument("--seq-max", type=int, default=None)
    ap.add_argument("--safety", type=float, default=0.6)
    ap.add_argument("--lora", action="store_true")
    ap.add_argument("--je-reg", action="store_true")
    args = ap.parse_args()
    print(
        calibrate_peak_vram(
            model_name=args.model_name,
            device=args.device,
            batch_size=args.batch_size,
            seq_max=args.seq_max,
            safety=args.safety,
            LORA=args.lora,
            JE_reg=args.je_reg,
        )
    )
