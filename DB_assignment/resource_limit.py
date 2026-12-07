# Peak-VRAM calibration for a caller-built NTConcatProbe.
# Two-point probe at (S1, S2) fits act ≈ c_linear * B * S + c_quad * B * S^2,
# then suggests a batch size at seq_max from free headroom.
from __future__ import annotations
import torch
import torch.nn.functional as F

from resource_accounting import (
    _is_oom,
    _release_cuda_module,
    allocated_mb,
    clear_cuda,
    peak_allocated_mb,
    solve_linear_quad,
)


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


def calibrate_peak_vram(
    wrapper,
    *,
    batch_size: int = 4,
    seq_max: int,
    seq_len_1: int | None = None,
    seq_len_2: int | None = None,
    je_loss=None,
    safety: float = 0.6,
    log=print,
) -> dict:
    # je_loss(ref_emb, alt_emb) -> scalar, already scaled. None is cross-entropy only.
    if not torch.cuda.is_available():
        raise RuntimeError("calibrate_peak_vram requires CUDA")

    device_t = torch.device(wrapper.device)
    vocab = int(wrapper.backbone.config.vocab_size)
    optimizer = params = None
    try:
        seq_max = int(seq_max)
        if seq_len_2 is None:
            seq_len_2 = max(2, int(0.95 * seq_max))
        if seq_len_1 is None:
            seq_len_1 = max(1, int(0.50 * seq_max))
        seq_len_1, seq_len_2 = int(seq_len_1), int(seq_len_2)
        if seq_len_1 >= seq_len_2:
            seq_len_1 = max(1, seq_len_2 - 1)
        log(f"probe seq lens: S1={seq_len_1} S2={seq_len_2} seq_max={seq_max}")

        wrapper.head.train()
        if wrapper.use_lora:
            wrapper.backbone.train()
        else:
            wrapper.backbone.eval()

        params = wrapper.trainable_parameters()
        optimizer = torch.optim.AdamW(params, lr=1e-3) if params else None
        use_amp = bool(getattr(wrapper, "fp16", False))
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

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
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                    logits, ref_emb, alt_emb = wrapper(ref_ids, ref_att, alt_ids, alt_att)
                    loss = F.cross_entropy(logits.float(), labels)
                    if je_loss is not None:
                        loss = loss + je_loss(ref_emb, alt_emb)
                scaler.scale(loss).backward()
                if optimizer is not None:
                    scaler.unscale_(optimizer)
                if params:
                    torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)
                if optimizer is not None:
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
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
            "hidden": int(wrapper.hidden_size),
            "device": str(device_t),
            "LORA": bool(wrapper.use_lora),
            "JE_reg": je_loss is not None,
        }
    except Exception as e:
        if _is_oom(e):
            log(f"OOM in calibrate_peak_vram: {e}")
        raise
    finally:
        _release_cuda_module(optimizer, params, wrapper, device=device_t, log=log)
