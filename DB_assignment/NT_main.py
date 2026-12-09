#!/usr/bin/env python
# coding: utf-8

# In[ ]:


#dependenciesm mlflow->benchmark, the rest for loading dataset.
#%pip install -q "datasets<3" pyfaidx peft mlflow scikit-learn matplotlib "transformers>=4.48,<5"


# In[ ]:


#helpers clone from github
#PAT = "secret"

#%cd /content
#!rm -rf data_structure_hw
#!git clone https://{PAT}@github.com/rewindgloryhoc-bit/data_structure_hw.git
#%cd /content/data_structure_hw/DB_assignment
#!ls


# In[ ]:


#configs
import sys
from pathlib import Path
import os

os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")

_HERE = Path.cwd()
for _cand in (_HERE.parent, _HERE):
    if (_cand / "path_helper.py").is_file():
        sys.path.insert(0, str(_cand.resolve()))
        break
else:
    raise FileNotFoundError("path_helper.py not found")

from path_helper import (
    COLAB,
    KAGGLE,
    LOCAL,
    ROOT,
    RUNPOD,
    ensure_import_path,
    resolve_paths,
)

ensure_import_path(_HERE)
from cache_data import load_or_cache_dataset

PATHS = resolve_paths("DB_assignment", "nucleotide-transformer")
DATADIR = PATHS.data_dir
ENCODE_DIR = PATHS.encode_dir
CKPT_DIR = PATHS.ckpt_dir
OUTPUT_DIR = PATHS.out_dir
# MLflow FileStore requires the tracking root to exist before start_run/log_*.
(OUTPUT_DIR / "mlruns").mkdir(parents=True, exist_ok=True)
MODEL_NAME = PATHS.model_path
TASK_NAME = "variant_effect_pathogenic_clinvar"
DATASET_NAME = "InstaDeepAI/genomics-long-range-benchmark"
SEQUENCE_LENGTH = 2048

from transformers import AutoConfig

_cfg = AutoConfig.from_pretrained(MODEL_NAME, trust_remote_code=True)
N_LAYERS = int(_cfg.num_hidden_layers)
HIDDEN_SIZE = int(_cfg.hidden_size)
INTERMEDIATE_SIZE = int(_cfg.intermediate_size)
EXTRACTED_LAYERS = (2, 4, 6, 8)
# PROBING=True: multi-layer mean-pool softmax mix + 3-layer head (current scheme).
# PROBING=False: full-depth last-layer mean-pool + single linear head (baseline).
PROBING = True
# Backbone is frozen. Trainable: per-layer softmax logits + input RMSNorm + 3-layer
# ReLU head on the H-dim (alt - ref) vector. Dims use // rounding.
_H = HIDDEN_SIZE
_D1 = (2 * _H) // 3
_D2 = _H // 2
TRAINABLE_PARAMS = (
    len(EXTRACTED_LAYERS) + _H
    + (_H * _D1 + _D1) + (_D1 * _D2 + _D2) + (_D2 * 2 + 2)
)

print(f"ROOT={ROOT} | LOCAL={LOCAL} | COLAB={COLAB} | KAGGLE={KAGGLE} | RUNPOD={RUNPOD}")
print(f"project_root={PATHS.project_root}")
print(f"DATADIR={DATADIR} | MODEL_NAME={MODEL_NAME} (source={PATHS.model_source})")
print(f"ENCODE_DIR={ENCODE_DIR} | CKPT_DIR={CKPT_DIR} | OUTPUT_DIR={OUTPUT_DIR}")
print(
    f"N_LAYERS={N_LAYERS} | HIDDEN_SIZE={HIDDEN_SIZE} | "
    f"INTERMEDIATE_SIZE={INTERMEDIATE_SIZE} | TRAINABLE_PARAMS={TRAINABLE_PARAMS:,}"
)


# In[ ]:


# Encoded data source. LOCAL: build the zip if it's missing. COLAB: require an uploaded zip.
import zipfile
from pathlib import Path

import numpy as np

max_length = SEQUENCE_LENGTH

if LOCAL:
    zip_path = PATHS.project_root / "clinvar_data.zip"
    if zip_path.is_file():
        print(f"zip already exists -> {zip_path}")
    else:
        from transformers import AutoTokenizer
        from cache_data import encode_or_open_memmap, load_or_cache_dataset

        # COLAB=True here means "allow download" even on a local machine.
        dataset = load_or_cache_dataset(
            DATADIR,
            dataset_name=DATASET_NAME,
            task_name=TASK_NAME,
            sequence_length=SEQUENCE_LENGTH,
            COLAB=True,
        )
        if dataset is None:
            raise RuntimeError(f"dataset missing under {DATADIR}")

        tokenizer = AutoTokenizer.from_pretrained(PATHS.model_path, trust_remote_code=True)
        for split_name in ("train", "test"):
            split = dataset[split_name]
            enc_dir = ENCODE_DIR / f"{split_name}_L{max_length}"
            encode_or_open_memmap(
                [split["ref_forward_sequence"], split["alt_forward_sequence"]],
                enc_dir,
                tokenizer,
                max_length,
                column_names=["ref", "alt"],
                labels=np.asarray(split["label"], dtype=np.int64),
            )
            if split_name == "train":
                np.save(enc_dir / "chromosomes.npy", np.asarray(split["chromosome"]))

        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for folder, arc_root in ((DATADIR, "data"), (ENCODE_DIR, "encoded")):
                for p in Path(folder).rglob("*"):
                    if p.is_file():
                        zf.write(p, arcname=str(Path(arc_root) / p.relative_to(folder)))
        print(f"wrote {zip_path} ({zip_path.stat().st_size / 1e6:.1f} MB) — upload this to Colab")

if COLAB:
    zip_path = Path("/content/clinvar_data.zip")
    if not zip_path.is_file():
        raise FileNotFoundError(f"{zip_path} not found — upload clinvar_data.zip to /content")
    # Zip restores data/ and encoded/ under project_root (DATADIR / ENCODE_DIR).
    print(f"found {zip_path} -> extracting to {PATHS.project_root}")
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(PATHS.project_root)
    print(f"extracted -> DATADIR={DATADIR} | ENCODE_DIR={ENCODE_DIR}")

dataset = load_or_cache_dataset(
    DATADIR,
    dataset_name=DATASET_NAME,
    task_name=TASK_NAME,
    sequence_length=SEQUENCE_LENGTH,
    COLAB=COLAB,
)
print(dataset)
if dataset is not None:
    for split_name, split in dataset.items():
        ref_lens = [len(s) for s in split["ref_forward_sequence"]]
        alt_lens = [len(s) for s in split["alt_forward_sequence"]]
        print(
            f"{split_name}: n={len(split)} | "
            f"ref len {min(ref_lens)}..{max(ref_lens)} | "
            f"alt len {min(alt_lens)}..{max(alt_lens)}"
        )


# In[2]:


from contextlib import nullcontext
from pathlib import Path
import copy

import matplotlib.pyplot as plt
import mlflow
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, roc_curve
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForMaskedLM, AutoTokenizer, set_seed
from transformers.optimization import get_cosine_with_min_lr_schedule_with_warmup

# Sibling modules in DB_assignment/ (path_helper bootstrap already ran above).
from experiment_tracker import (
    ExperimentTracker,
    StepTimer,
    cuda_peak_mb,
    reset_cuda_peak,
)
from get_batch import (
    PinnedTokenBatcher,
    iter_random_batches,
    iter_sequential_batches,
)
from cache_data import encode_or_open_memmap, open_token_memmap
from k_fold import group_kfold

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"DEVICE={DEVICE} | PATHS.project_root={PATHS.project_root}")


# In[ ]:


def vicreg_loss(
    z1: torch.Tensor,
    z2: torch.Tensor,
    *,
    lambda_inv: float = 25.0,
    mu_var: float = 25.0,
    nu_cov: float = 1.0,
    eps: float = 1e-4,
) -> torch.Tensor:
    """VICReg on two views (B, D). Paper defaults λ=25, μ=25, ν=1."""
    if z1.ndim != 2 or z2.ndim != 2 or z1.shape != z2.shape:
        raise ValueError(f"expected matching (B, D), got {tuple(z1.shape)} vs {tuple(z2.shape)}")
    if z1.shape[0] < 2:
        raise ValueError("VICReg needs batch size >= 2")

    z1 = z1.float()
    z2 = z2.float()
    B, D = z1.shape

    inv = F.mse_loss(z1, z2)

    def _var(z):
        std = torch.sqrt(z.var(dim=0, unbiased=False) + eps)
        return torch.mean(F.relu(1.0 - std))

    def _cov(z):
        z = z - z.mean(dim=0)
        cov = (z.T @ z) / (B - 1)
        off = cov.pow(2).sum() - cov.diagonal().pow(2).sum()
        return off / D

    return lambda_inv * inv + mu_var * (_var(z1) + _var(z2)) + nu_cov * (_cov(z1) + _cov(z2))


def pair_cosine(ref_emb, alt_emb) -> torch.Tensor:
    # cosine_similarity is in [-1, 1]. Map onto [0, 1], where 1 is the same direction.
    cos = F.cosine_similarity(ref_emb.float(), alt_emb.float(), dim=-1)
    return (cos + 1.0) * 0.5


def cos_reg_loss(ref_emb, alt_emb, labels, margin: float = 0.5):
    # Pooled (B, H) views. cos_sim is in [0, 1].
    # y=1: penalize similarity above the margin. y=0: pull similarity toward 1.
    y = labels.float()
    cos_sim = pair_cosine(ref_emb, alt_emb)
    return (y * F.relu(cos_sim - float(margin)) + (1.0 - y) * (1.0 - cos_sim)).mean()


def mean_pool(hidden: torch.Tensor, att: torch.Tensor) -> torch.Tensor:
    mask = att.unsqueeze(-1).to(dtype=hidden.dtype)
    return (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)


class NTConcatProbe(nn.Module):
    def __init__(
        self,
        backbone,
        *,
        probing: bool = True,
        extract_layers: tuple[int, ...] = EXTRACTED_LAYERS,
        LORA: bool = False,
        lora_r: int = 8,
        lora_alpha: int = 16,
        lora_target_modules: tuple[str, ...] = (
            "query",
            "key",
            "value",
            "attention.output.dense",
        ),
        device: str = DEVICE,
    ):
        super().__init__()
        self.device = torch.device(device)
        self.use_lora = bool(LORA)
        self.probing = bool(probing)
        hidden = int(backbone.config.hidden_size)
        self.hidden_size = hidden
        self.extract_layers = tuple(int(i) for i in extract_layers)

        encoder = backbone.esm.encoder
        n_full = len(encoder.layer)
        if self.probing:
            # Keep only blocks up to the deepest extracted layer; drop the rest to save
            # per-step time. emb_layer_norm_after is trained for the full depth, so with
            # a shorter stack it would wrongly normalize the new last layer -> remove it.
            n_keep = max(self.extract_layers)
            if n_keep < 1 or n_keep > n_full:
                raise ValueError(f"extract_layers={self.extract_layers} need 1..{n_full}")
            encoder.layer = encoder.layer[:n_keep]
            encoder.emb_layer_norm_after = None
            backbone.config.num_hidden_layers = n_keep

        # Base NT weights stay frozen always. LoRA only adds small trainable adapters.
        for p in backbone.parameters():
            p.requires_grad = False

        if self.use_lora:
            cfg = LoraConfig(
                r=int(lora_r),
                lora_alpha=int(lora_alpha),
                lora_dropout=0.0,
                target_modules=list(lora_target_modules),
                bias="none",
                modules_to_save=None,
            )
            backbone = get_peft_model(backbone, cfg)
            for n, p in backbone.named_parameters():
                p.requires_grad = ("lora_" in n)

        self.backbone = backbone.to(self.device)
        if self.use_lora:
            # Recompute each block's activations during backward instead of storing
            # every attention/FFN tensor, so a much larger batch fits in VRAM. The
            # frozen embeddings must emit grad so the reentrant checkpoints connect.
            encoder.gradient_checkpointing = True
            self.backbone.config.use_cache = False
            self.backbone.enable_input_require_grads()
        if self.probing:
            # Learnable per-layer mixing weights (softmax over the extracted layers).
            self.layer_logits = nn.Parameter(
                torch.zeros(len(self.extract_layers), device=self.device)
            )
            # Head on the 4H feature [h_ref, h_alt, h_alt-h_ref, h_ref*h_alt]:
            # RMSNorm -> (4H, 2H//3) -> ReLU -> (2H//3, H//2) -> ReLU -> (H//2, 2).
            d1 = (2 * hidden) // 3
            d2 = hidden // 2
            self.head = nn.Sequential(
                nn.RMSNorm(4 * hidden),
                nn.Linear(4 * hidden, d1),
                nn.ReLU(),
                nn.Linear(d1, d2),
                nn.ReLU(),
                nn.Linear(d2, 2),
            ).to(self.device)
            last = self.head[-1]
        else:
            # ESM classification head (dense -> tanh -> out_proj). Input is 4H
            # because token 0 is the ref/alt feature, not a single H vector.
            drop_p = float(backbone.config.hidden_dropout_prob)
            self.head = nn.Sequential(
                nn.Dropout(drop_p),
                nn.Linear(4 * hidden, hidden),
                nn.Tanh(),
                nn.Dropout(drop_p),
                nn.Linear(hidden, 2),
            ).to(self.device)
            last = self.head[-1]
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)

    def _encode_one(self, ids: torch.Tensor, att: torch.Tensor) -> torch.Tensor:
        # Grad context ≠ unfreezing: base weights still have requires_grad=False.
        # With LoRA we must keep autograd on so adapter mats get gradients.
        # self.backbone.esm(...) skips the unused (B, S, vocab) MLM head.
        ctx = nullcontext() if self.use_lora else torch.no_grad()
        with ctx:
            out = self.backbone.esm(
                input_ids=ids,
                attention_mask=att,
                output_hidden_states=True,
            )
            hs = out.hidden_states
            if not self.probing:
                # Full last-layer sequence (B, S, H). The ESM head reads token 0.
                emb = hs[-1]
                return emb.detach() if not self.use_lora else emb
            # Mean-pool each extracted layer, then non-affine RMSNorm so layer scales
            # are comparable before the softmax mix.
            pooled = [
                F.rms_norm(mean_pool(hs[i], att), (self.hidden_size,))
                for i in self.extract_layers
            ]
            stack = torch.stack(pooled, dim=1)  # (B, K, H)
            if not self.use_lora:
                stack = stack.detach()
        # Weighted sum outside no_grad so layer_logits keeps gradients.
        w = self.layer_logits.softmax(dim=0)
        return (stack * w.view(1, -1, 1)).sum(dim=1)

    def forward(self, ref_ids, ref_att, alt_ids, alt_att, *, use_head: bool = True):
        ref_emb = self._encode_one(ref_ids, ref_att)
        alt_emb = self._encode_one(alt_ids, alt_att)
        if not self.probing:
            # EsmClassificationHead reads <s> (index 0), not a mean over tokens.
            ref_emb = ref_emb[:, 0]
            alt_emb = alt_emb[:, 0]
        if not use_head:
            return None, ref_emb, alt_emb
        feats = torch.cat(
            [ref_emb, alt_emb, alt_emb - ref_emb, ref_emb * alt_emb], dim=-1
        )
        logits = self.head(feats)
        return logits, ref_emb, alt_emb

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]

    def param_groups(self, weight_decay: float, exclude=()):
        # 1D tensors (biases, RMSNorm weights, layer_logits) skip weight decay.
        skip = {id(p) for p in exclude}
        decay, no_decay = [], []
        for p in self.parameters():
            if not p.requires_grad or id(p) in skip:
                continue
            (no_decay if p.ndim <= 1 else decay).append(p)
        groups = []
        if decay:
            groups.append({"params": decay, "weight_decay": float(weight_decay)})
        if no_decay:
            groups.append({"params": no_decay, "weight_decay": 0.0})
        return groups

def _build_wrapper(
    backbone,
    *,
    LORA,
    lora_r,
    lora_alpha,
    lora_target_modules,
    device,
    probing=True,
    extract_layers=EXTRACTED_LAYERS,
    fp16=True,
):
    # LoRA mutates the module tree — deepcopy base so folds stay independent.
    bb = copy.deepcopy(backbone) if LORA else backbone
    wrapper = NTConcatProbe(
        bb,
        probing=probing,
        extract_layers=extract_layers,
        LORA=LORA,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
        lora_target_modules=lora_target_modules,
        device=device,
    )
    # Weights stay fp32; fp16 means mixed precision (autocast + GradScaler) at train.
    wrapper.fp16 = bool(fp16)
    return wrapper


# In[ ]:


@torch.no_grad()
def evaluate(
    wrapper,
    mm,
    batch_size,
    max_length,
    device,
    log=print,
    indices=None,
    *,
    score="logits",
    cos_margin=0.5,
):
    # score="logits": P(y=1) from the linear head.
    # score="cosine": one score per pair in [0, 1]. AUC uses 1 - cos_sim so a lower
    # similarity ranks as more pathogenic.
    if score not in ("logits", "cosine"):
        raise ValueError(f"score must be 'logits' or 'cosine', got {score!r}")
    wrapper.head.eval()
    wrapper.backbone.eval()
    use_amp = getattr(wrapper, "fp16", False) and str(device).startswith("cuda")
    batcher = PinnedTokenBatcher(batch_size, max_length, device=device, n_seqs=2)
    correct = 0
    total = 0
    loss_sum = 0.0
    cos_sum = 0.0
    probs, trues = [], []
    for seqs, labels in iter_sequential_batches(
        mm, batcher, batch_size, indices=indices
    ):
        (ref_ids, ref_att), (alt_ids, alt_att) = seqs
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            if score == "cosine":
                _, ref_emb, alt_emb = wrapper(
                    ref_ids, ref_att, alt_ids, alt_att, use_head=False
                )
                cos_sim = pair_cosine(ref_emb, alt_emb)
                loss_sum += float(
                    cos_reg_loss(ref_emb, alt_emb, labels, margin=cos_margin).item()
                ) * int(labels.numel())
                cos_sum += float(cos_sim.sum().item())
                # 1 - similarity is in [0, 1]. Higher means less aligned, so more pathogenic.
                probs.append((1.0 - cos_sim).cpu())
            else:
                logits, _, _ = wrapper(ref_ids, ref_att, alt_ids, alt_att)
                logits = logits.float()
                loss_sum += float(F.cross_entropy(logits, labels, reduction="sum").item())
                pred = logits.argmax(dim=-1)
                correct += int((pred == labels).sum().item())
                probs.append(logits.softmax(dim=-1)[:, 1].cpu())
        total += int(labels.numel())
        trues.append(labels.cpu())
    # AUC ranks the whole holdout, so compute once on all rows (not per-batch).
    y_prob = torch.cat(probs).numpy()
    y_true = torch.cat(trues).numpy()
    roc_auc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else float("nan")
    metrics = {
        "overall_acc": None if score == "cosine" else correct / max(total, 1),
        "cos_sim": None if score == "logits" else cos_sum / max(total, 1),
        "ce": loss_sum / max(total, 1),
        "roc_auc": roc_auc,
        "n": total,
        "y_true": y_true,
        "y_prob": y_prob,
        "score": score,
    }
    if score == "cosine":
        log(
            f"eval cos_sim={metrics['cos_sim']:.4f} | cos={metrics['ce']:.4f} | "
            f"roc_auc={metrics['roc_auc']:.4f} | n={total}"
        )
    else:
        log(
            f"eval overall_acc={metrics['overall_acc']:.4f} | ce={metrics['ce']:.4f} | "
            f"roc_auc={metrics['roc_auc']:.4f} | n={total}"
        )
    return metrics


def roc_curve_figure(y_true, y_prob, title):
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc = roc_auc_score(y_true, y_prob)
    fig, ax = plt.subplots()
    ax.plot(fpr, tpr, label=f"AUC={auc:.4f}")
    ax.plot([0, 1], [0, 1], "--", color="gray")
    ax.set_xlabel("FPR")
    ax.set_ylabel("TPR")
    ax.set_title(title)
    ax.legend(loc="lower right")
    return fig


def log_roc_curve(fold_run, metrics, title, artifact_file):
    # Single-class slices make AUC undefined; roc_curve would also be degenerate.
    # Logs onto whichever MLflow run is active (nested fold or parent sweep run).
    del fold_run
    if not np.isfinite(metrics["roc_auc"]):
        return
    (OUTPUT_DIR / "mlruns").mkdir(parents=True, exist_ok=True)
    fig = roc_curve_figure(metrics["y_true"], metrics["y_prob"], title)
    mlflow.log_figure(fig, artifact_file)
    plt.close(fig)


def train_loop(
    wrapper,
    mm,
    *,
    batch_size: int,
    max_steps: int,
    max_length: int,
    lr: float,
    warmup_steps: int,
    weight_decay: float,
    JE_reg: bool,
    je_weight: float,
    lambda_inv: float,
    mu_var: float,
    nu_cov: float,
    vicreg_eps: float,
    COSREG: bool = False,
    cos_weight: float = 0.1,
    cos_margin: float = 0.5,
    COS_TRAIN: bool = False,
    UPTRAIN: bool = False,
    up_steps: int = 500,
    seed: int,
    device: str,
    fold_run=None,
    indices=None,
    check_eval: bool = False,
    check_steps: int = 500,
    eval_indices=None,
    log=print,
):
    if UPTRAIN and not COS_TRAIN:
        log("UPTRAIN=True ignored because COS_TRAIN=False")
        UPTRAIN = False

    # cos-train: cos_reg_loss on the two embeddings, linear head unused, no cross-entropy.
    # uptrain: attach that head and continue with the usual loss for up_steps.
    if COS_TRAIN:
        phases = [("cos-train", int(max_steps), True)]
        if UPTRAIN and int(up_steps) > 0:
            phases.append(("uptrain", int(up_steps), False))
    else:
        phases = [("train", int(max_steps), False)]

    use_amp = getattr(wrapper, "fp16", False) and str(device).startswith("cuda")
    batcher = PinnedTokenBatcher(batch_size, max_length, device=device, n_seqs=2)
    gen = iter_random_batches(mm, batcher, batch_size, seed=seed, indices=indices)
    use_cuda_timer = str(device).startswith("cuda") and torch.cuda.is_available()

    global_step = 0
    optimizer = None
    for phase_name, n_steps, cos_only in phases:
        if n_steps <= 0:
            log(f"{phase_name} skipped | steps=0")
            continue
        for p in wrapper.head.parameters():
            p.requires_grad = not cos_only
        groups = wrapper.param_groups(
            weight_decay, exclude=wrapper.head.parameters() if cos_only else ()
        )
        if not groups:
            raise RuntimeError(
                f"{phase_name}: no trainable parameters"
                + (" (the linear head is not used during COS_TRAIN)" if cos_only else "")
            )
        params = [p for group in groups for p in group["params"]]
        optimizer = torch.optim.AdamW(groups, lr=lr)
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        phase_warmup = min(int(warmup_steps), n_steps)
        lr_min = lr / 10.0
        scheduler = get_cosine_with_min_lr_schedule_with_warmup(
            optimizer,
            num_warmup_steps=phase_warmup,
            num_training_steps=n_steps,
            min_lr=lr_min,
        )
        if cos_only:
            log(
                f"COS_TRAIN | steps={n_steps} | margin={cos_margin} | "
                f"loss=cos_reg_loss(ref, alt) | linear head not used"
            )
            wrapper.head.eval()
        else:
            if phase_name == "uptrain":
                log(f"UPTRAIN | steps={n_steps} | linear head attached")
            wrapper.head.train()
        log(
            f"lr schedule | lr_max={lr:.2e} | lr_min={lr_min:.2e} | "
            f"warmup_steps={phase_warmup} | max_steps={n_steps}"
        )
        if wrapper.use_lora:
            wrapper.backbone.train()
        else:
            wrapper.backbone.eval()

        for local_step in range(n_steps):
            step = global_step + local_step
            seqs, labels = next(gen)
            (ref_ids, ref_att), (alt_ids, alt_att) = seqs
            optimizer.zero_grad(set_to_none=True)
            if fold_run is not None and use_cuda_timer:
                reset_cuda_peak(device)

            timer_ctx = StepTimer(device) if use_cuda_timer else nullcontext()
            with timer_ctx as timer:
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                    if cos_only:
                        _, ref_emb, alt_emb = wrapper(
                            ref_ids, ref_att, alt_ids, alt_att, use_head=False
                        )
                        ce = None
                        je = None
                        cos = cos_reg_loss(ref_emb, alt_emb, labels, margin=cos_margin)
                        loss = cos
                        logits = None
                    else:
                        logits, ref_emb, alt_emb = wrapper(
                            ref_ids, ref_att, alt_ids, alt_att
                        )
                        ce = F.cross_entropy(logits.float(), labels)
                        je = None
                        cos = None
                        loss = ce
                        if JE_reg:
                            je = vicreg_loss(
                                ref_emb,
                                alt_emb,
                                lambda_inv=lambda_inv,
                                mu_var=mu_var,
                                nu_cov=nu_cov,
                                eps=vicreg_eps,
                            )
                            loss = loss + float(je_weight) * je
                        if COSREG:
                            cos = cos_reg_loss(
                                ref_emb, alt_emb, labels, margin=cos_margin
                            )
                            loss = loss + float(cos_weight) * cos
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()

            with torch.no_grad():
                if cos_only:
                    acc = None
                    cos_sim_mean = float(pair_cosine(ref_emb, alt_emb).mean().item())
                else:
                    acc = float((logits.argmax(dim=-1) == labels).float().mean().item())
                    cos_sim_mean = None
            step_time = getattr(timer, "seconds", None)
            je_str = f" | je={float(je):.4f}" if je is not None else ""
            cos_str = f" | cos={float(cos):.4f}" if cos is not None else ""
            acc_str = f" | acc={acc:.3f}" if acc is not None else ""
            sim_str = f" | cos_sim={cos_sim_mean:.3f}" if cos_sim_mean is not None else ""
            time_str = f" | time={step_time:.3f}s" if step_time is not None else ""
            log(
                f"Step {step} | {phase_name} | loss={float(loss):.4f}"
                f"{je_str}{cos_str}{sim_str}{acc_str} | lr={optimizer.param_groups[0]['lr']:.2e}"
                f"{time_str}"
            )

            if fold_run is not None:
                loss_components = {}
                if ce is not None:
                    loss_components["ce"] = float(ce)
                if je is not None:
                    loss_components["je"] = float(je)
                if cos is not None:
                    loss_components["cos"] = float(cos)
                fold_run.log_step(
                    step,
                    loss_components,
                    overall_acc=acc,
                    step_time_s=step_time,
                    peak_vram_mb=cuda_peak_mb(device) if use_cuda_timer else None,
                    extra_metrics=(
                        {"cos_sim": cos_sim_mean} if cos_sim_mean is not None else None
                    ),
                )

            if (
                check_eval
                and check_steps
                and eval_indices is not None
                and ((step + 1) % int(check_steps) == 0)
            ):
                check_metrics = evaluate(
                    wrapper,
                    mm,
                    batch_size,
                    max_length,
                    device,
                    log=log,
                    indices=eval_indices,
                    score="cosine" if cos_only else "logits",
                    cos_margin=cos_margin,
                )
                if cos_only:
                    log(
                        f"check_eval @ step {step + 1} | "
                        f"cos_sim={check_metrics['cos_sim']:.4f} | "
                        f"cos_auc={check_metrics['roc_auc']:.4f} | "
                        f"cos={check_metrics['ce']:.4f}"
                    )
                    extra_metrics = {
                        "check/cos_sim": float(check_metrics["cos_sim"]),
                        "check/auc": float(check_metrics["roc_auc"]),
                        "check/cos": float(check_metrics["ce"]),
                    }
                else:
                    log(
                        f"check_eval @ step {step + 1} | "
                        f"val overall_acc={check_metrics['overall_acc']:.4f} | "
                        f"ce={check_metrics['ce']:.4f} | "
                        f"roc_auc={check_metrics['roc_auc']:.4f}"
                    )
                    extra_metrics = {
                        "eval_acc": float(check_metrics["overall_acc"]),
                        "check/ce": float(check_metrics["ce"]),
                        "check/auc": float(check_metrics["roc_auc"]),
                    }
                if fold_run is not None:
                    fold_run.log_step(step, {}, extra_metrics=extra_metrics)
                    log_roc_curve(
                        fold_run,
                        check_metrics,
                        f"ROC check step {step + 1}",
                        f"roc_check_step{step + 1}.png",
                    )
                if cos_only:
                    wrapper.head.eval()
                else:
                    wrapper.head.train()
                if wrapper.use_lora:
                    wrapper.backbone.train()
                else:
                    wrapper.backbone.eval()

        global_step += n_steps

    for p in wrapper.head.parameters():
        p.requires_grad = True
    return {"wrapper": wrapper, "optimizer": optimizer}

def run_kfold_cv(
    backbone,
    train_mm,
    chromosomes,
    labels,
    *,
    n_folds: int = 10,
    single_fold: bool = True,
    fold_id: int = 0,
    batch_size: int = 8,
    max_steps: int = 500,
    max_length: int,
    lr: float,
    warmup_steps: int,
    weight_decay: float,
    JE_reg: bool,
    je_weight: float,
    lambda_inv: float,
    mu_var: float,
    nu_cov: float,
    vicreg_eps: float,
    COSREG: bool,
    cos_weight: float,
    cos_margin: float,
    COS_TRAIN: bool = False,
    UPTRAIN: bool = False,
    up_steps: int = 500,
    LORA: bool,
    lora_r: int,
    lora_alpha: int,
    lora_target_modules: tuple[str, ...],
    probing: bool = True,
    fp16: bool = True,
    seed: int,
    device: str,
    out_dir: Path,
    check_eval: bool = True,
    check_steps: int = 500,
    track: bool = True,
    experiment_name: str = "nt-clinvar",
    run_name: str | None = None,
    log=print,
):
    if check_eval and not single_fold:
        raise ValueError("check_eval=True requires single_fold=True")
    # Chromosome groups + label balance via StratifiedGroupKFold.
    splits, chrom_to_fold = group_kfold(
        chromosomes, y=labels, n_folds=n_folds, seed=seed
    )
    log(f"chromosome → fold: {chrom_to_fold}")

    if single_fold:
        fold_id = int(fold_id)
        if fold_id < 0 or fold_id >= n_folds:
            raise ValueError(f"fold_id={fold_id} out of range for n_folds={n_folds}")
        run_splits = [(fold_id, splits[fold_id])]
        log(f"single_fold=True → only fold {fold_id} (fixed val chroms)")
    else:
        run_splits = list(enumerate(splits))
        log(f"single_fold=False → full {n_folds}-fold CV")

    params = {
        "n_folds": n_folds,
        "single_fold": single_fold,
        "fold_id": fold_id if single_fold else None,
        "batch_size": batch_size,
        "max_steps": max_steps,
        "max_length": max_length,
        "lr": lr,
        "warmup_steps": warmup_steps,
        "weight_decay": weight_decay,
        "JE_reg": JE_reg,
        "je_weight": je_weight,
        "COSREG": COSREG,
        "cos_weight": cos_weight,
        "cos_margin": cos_margin,
        "COS_TRAIN": COS_TRAIN,
        "UPTRAIN": UPTRAIN,
        "up_steps": up_steps,
        "LORA": LORA,
        "lora_r": lora_r,
        "lora_alpha": lora_alpha,
        "probing": probing,
        "fp16": fp16,
        "seed": seed,
        "check_eval": check_eval,
        "check_steps": check_steps,
    }

    fold_metrics = []

    def _one_fold(fold_i, train_idx, val_idx, fold_run=None):
        val_chroms = sorted(set(np.asarray(chromosomes)[val_idx].tolist()), key=str)
        log(
            f"===== fold {fold_i + 1}/{n_folds} | "
            f"train={len(train_idx)} | val={len(val_idx)} | val_chroms={val_chroms} ====="
        )
        if len(train_idx) < batch_size:
            raise ValueError(
                f"fold {fold_i}: train n={len(train_idx)} < batch_size={batch_size}"
            )

        wrapper = _build_wrapper(
            backbone,
            LORA=LORA,
            lora_r=lora_r,
            lora_alpha=lora_alpha,
            lora_target_modules=lora_target_modules,
            device=device,
            probing=probing,
            fp16=fp16,
        )
        train_loop(
            wrapper,
            train_mm,
            batch_size=batch_size,
            max_steps=max_steps,
            max_length=max_length,
            lr=lr,
            warmup_steps=warmup_steps,
            weight_decay=weight_decay,
            JE_reg=JE_reg,
            je_weight=je_weight,
            lambda_inv=lambda_inv,
            mu_var=mu_var,
            nu_cov=nu_cov,
            vicreg_eps=vicreg_eps,
            COSREG=COSREG,
            cos_weight=cos_weight,
            cos_margin=cos_margin,
            COS_TRAIN=COS_TRAIN,
            UPTRAIN=UPTRAIN,
            up_steps=up_steps,
            seed=seed + fold_i,
            device=device,
            fold_run=fold_run,
            indices=train_idx,
            check_eval=check_eval,
            check_steps=check_steps,
            eval_indices=val_idx if check_eval else None,
            log=log,
        )
        metrics = evaluate(
            wrapper,
            train_mm,
            batch_size,
            max_length,
            device,
            log=log,
            indices=val_idx,
            score="cosine" if COS_TRAIN and not UPTRAIN else "logits",
            cos_margin=cos_margin,
        )
        metrics["fold"] = fold_i
        metrics["val_chroms"] = val_chroms
        fold_metrics.append(metrics)
        if fold_run is not None:
            holdout = {
                "ce": metrics["ce"],
                "roc_auc": metrics["roc_auc"],
                "n": metrics["n"],
                "val_chroms": val_chroms,
            }
            if metrics["score"] == "cosine":
                holdout["cos_sim"] = metrics["cos_sim"]
            else:
                holdout["overall_acc"] = metrics["overall_acc"]
            fold_run.record_eval(holdout)
            log_roc_curve(
                fold_run,
                metrics,
                f"ROC holdout fold {fold_i}",
                f"roc_holdout_fold{fold_i}.png",
            )
        del wrapper
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    run_name = run_name or (
        f"{experiment_name}-fold{fold_id}"
        if single_fold
        else f"{experiment_name}-cv"
    )
    params["run_name"] = run_name
    if track:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        (Path(out_dir) / "mlruns").mkdir(parents=True, exist_ok=True)
        with ExperimentTracker(
            experiment_name,
            out_dir=out_dir,
            run_name=run_name,
            params=params,
            log=log,
        ) as tr:
            for fold_i, (train_idx, val_idx) in run_splits:
                with tr.fold(fold_i) as fold_run:
                    _one_fold(fold_i, train_idx, val_idx, fold_run)
            # Step curves stay on the nested fold run. The parent run also gets
            # the holdout numbers so a sweep can sort runs in one experiment.
            if fold_metrics:
                holdout_metrics = {
                    "holdout/roc_auc": float(
                        np.mean([m["roc_auc"] for m in fold_metrics])
                    ),
                    "holdout/ce": float(np.mean([m["ce"] for m in fold_metrics])),
                }
                if fold_metrics[0].get("score") == "cosine":
                    holdout_metrics["holdout/cos_sim"] = float(
                        np.mean([m["cos_sim"] for m in fold_metrics])
                    )
                else:
                    holdout_metrics["holdout/overall_acc"] = float(
                        np.mean([m["overall_acc"] for m in fold_metrics])
                    )
                mlflow.log_metrics(holdout_metrics)
                if len(fold_metrics) == 1:
                    log_roc_curve(
                        tr,
                        fold_metrics[0],
                        f"ROC holdout {run_name}",
                        "roc_holdout.png",
                    )
    else:
        for fold_i, (train_idx, val_idx) in run_splits:
            _one_fold(fold_i, train_idx, val_idx, None)

    cosine_eval = bool(fold_metrics) and fold_metrics[0].get("score") == "cosine"
    if cosine_eval:
        vals = np.array([m["cos_sim"] for m in fold_metrics], dtype=np.float64)
        summary_value = float(vals.mean())
        summary_std = float(vals.std(ddof=0)) if len(vals) > 1 else 0.0
        value_key = "mean_cos_sim"
    else:
        vals = np.array([m["overall_acc"] for m in fold_metrics], dtype=np.float64)
        summary_value = float(vals.mean())
        summary_std = float(vals.std(ddof=0)) if len(vals) > 1 else 0.0
        value_key = "mean_overall_acc"
    summary = {
        "n_folds": n_folds,
        "single_fold": single_fold,
        "folds_run": [m["fold"] for m in fold_metrics],
        value_key: summary_value,
        "std_" + value_key[len("mean_"):]: summary_std,
        "fold_metrics": fold_metrics,
        "chrom_to_fold": chrom_to_fold,
    }
    log(
        f"CV done | folds={summary['folds_run']} | "
        f"{value_key}={summary_value:.4f} ± {summary_std:.4f}"
    )
    return summary


def main(
    batch_size: int = 64,
    max_steps: int = 1000,
    lr: float = 3e-3,
    warmup_steps: int = 30,
    weight_decay: float = 1e-2,
    JE_reg: bool = False,
    je_weight: float = 1.0,
    lambda_inv: float = 25.0,
    mu_var: float = 25.0,
    nu_cov: float = 1.0,
    vicreg_eps: float = 1e-4,
    COSREG: bool = False,
    cos_weight: float = 0.1,
    cos_margin: float = 0.5,
    COS_TRAIN: bool = False,
    UPTRAIN: bool = False,
    up_steps: int = 500,
    LORA: bool = False,
    lora_r: int = 2,
    lora_alpha: int = 2,
    lora_target_modules: tuple[str, ...] = (
        "query",
        "key",
        "value",
        "attention.output.dense",
    ),
    probing: bool = True,
    fp16: bool = True,
    seed: int = 42,
    device: str = DEVICE,
    n_folds: int = 10,
    single_fold: bool = True,
    fold_id: int = 0,
    check_eval: bool = True,
    check_steps: int = 500,
    run_cv: bool = True,
    run_full_train: bool = False,
    run_test: bool = False,
    track: bool = True,
    experiment_name: str = "nt-clinvar",
    run_name: str | None = None,
    log=print,
):
    set_seed(seed)

    train_dir = ENCODE_DIR / f"train_L{max_length}"
    test_dir = ENCODE_DIR / f"test_L{max_length}"
    groups_path = train_dir / "chromosomes.npy"
    need_test = run_full_train or run_test
    train_cached = (train_dir / "meta.json").is_file() and groups_path.is_file()
    test_cached = (test_dir / "meta.json").is_file()

    if not train_cached:
        raise FileNotFoundError(
            f"encoded train missing at {train_dir} (need meta.json and chromosomes.npy)"
        )
    log(f"encoded train exists -> {train_dir}")
    train_mm = open_token_memmap(train_dir)
    chromosomes = np.load(groups_path, allow_pickle=True)
    labels = np.asarray(train_mm["labels"])

    test_mm = None
    if need_test:
        if not test_cached:
            raise FileNotFoundError(f"encoded test missing at {test_dir}")
        log(f"encoded test exists -> {test_dir}")
        test_mm = open_token_memmap(test_dir)

    backbone = AutoModelForMaskedLM.from_pretrained(MODEL_NAME, trust_remote_code=True)

    cv_summary = None
    if run_cv:
        cv_summary = run_kfold_cv(
            backbone,
            train_mm,
            chromosomes,
            labels,
            n_folds=n_folds,
            single_fold=single_fold,
            fold_id=fold_id,
            batch_size=batch_size,
            max_steps=max_steps,
            max_length=max_length,
            lr=lr,
            warmup_steps=warmup_steps,
            weight_decay=weight_decay,
            JE_reg=JE_reg,
            je_weight=je_weight,
            lambda_inv=lambda_inv,
            mu_var=mu_var,
            nu_cov=nu_cov,
            vicreg_eps=vicreg_eps,
            COSREG=COSREG,
            cos_weight=cos_weight,
            cos_margin=cos_margin,
            COS_TRAIN=COS_TRAIN,
            UPTRAIN=UPTRAIN,
            up_steps=up_steps,
            LORA=LORA,
            lora_r=lora_r,
            lora_alpha=lora_alpha,
            lora_target_modules=lora_target_modules,
            probing=probing,
            fp16=fp16,
            seed=seed,
            device=device,
            out_dir=OUTPUT_DIR,
            check_eval=check_eval,
            check_steps=check_steps,
            track=track,
            experiment_name=experiment_name,
            run_name=run_name,
            log=log,
        )

    wrapper = None
    metrics = None
    if run_full_train:
        # Train on every training row. Test is scored once at the end, not each check step.
        full_name = run_name or f"{experiment_name}-full"
        full_params = {
            "train_split": "full",
            "eval_split": "test" if run_test else None,
            "batch_size": batch_size,
            "max_steps": max_steps,
            "max_length": max_length,
            "lr": lr,
            "warmup_steps": warmup_steps,
            "weight_decay": weight_decay,
            "JE_reg": JE_reg,
            "COSREG": COSREG,
            "cos_weight": cos_weight,
            "cos_margin": cos_margin,
            "COS_TRAIN": COS_TRAIN,
            "UPTRAIN": UPTRAIN,
            "up_steps": up_steps,
            "LORA": LORA,
            "lora_r": lora_r,
            "lora_alpha": lora_alpha,
            "probing": probing,
            "fp16": fp16,
            "seed": seed,
            "run_name": full_name,
        }

        def _train_full(step_log=None):
            trained = _build_wrapper(
                backbone,
                LORA=LORA,
                lora_r=lora_r,
                lora_alpha=lora_alpha,
                lora_target_modules=lora_target_modules,
                device=device,
                probing=probing,
                fp16=fp16,
            )
            n_trainable = sum(p.numel() for p in trained.trainable_parameters())
            log(
                f"full-train | trainable={n_trainable:,} | H={trained.hidden_size} | "
                f"JE_reg={JE_reg} | COS_TRAIN={COS_TRAIN} | UPTRAIN={UPTRAIN} | "
                f"up_steps={up_steps} | LORA={LORA} | batch_size={batch_size}"
            )
            train_loop(
                trained,
                train_mm,
                batch_size=batch_size,
                max_steps=max_steps,
                max_length=max_length,
                lr=lr,
                warmup_steps=warmup_steps,
                weight_decay=weight_decay,
                JE_reg=JE_reg,
                je_weight=je_weight,
                lambda_inv=lambda_inv,
                mu_var=mu_var,
                nu_cov=nu_cov,
                vicreg_eps=vicreg_eps,
                COSREG=COSREG,
                cos_weight=cos_weight,
                cos_margin=cos_margin,
                COS_TRAIN=COS_TRAIN,
                UPTRAIN=UPTRAIN,
                up_steps=up_steps,
                seed=seed,
                device=device,
                fold_run=step_log,
                check_eval=False,
                log=log,
            )
            test_metrics = None
            if run_test and test_mm is not None:
                test_metrics = evaluate(
                    trained,
                    test_mm,
                    batch_size,
                    max_length,
                    device,
                    log=log,
                    score="cosine" if COS_TRAIN and not UPTRAIN else "logits",
                    cos_margin=cos_margin,
                )
                if step_log is not None:
                    test_logged = {
                        "test/roc_auc": float(test_metrics["roc_auc"]),
                        "test/ce": float(test_metrics["ce"]),
                    }
                    if test_metrics["score"] == "cosine":
                        test_logged["test/cos_sim"] = float(test_metrics["cos_sim"])
                    else:
                        test_logged["test/overall_acc"] = float(test_metrics["overall_acc"])
                    mlflow.log_metrics(test_logged)
                    log_roc_curve(
                        step_log,
                        test_metrics,
                        f"ROC test {full_name}",
                        "roc_test.png",
                    )
            return trained, test_metrics

        if track:
            with ExperimentTracker(
                experiment_name,
                out_dir=OUTPUT_DIR,
                run_name=full_name,
                params=full_params,
                log=log,
            ) as tr:
                wrapper, metrics = _train_full(tr)
        else:
            wrapper, metrics = _train_full(None)

    return {
        "wrapper": wrapper,
        "cv_summary": cv_summary,
        "metrics": metrics,
    }


# In[ ]:


# VRAM two-point fit → suggested_batch_size (CUDA). Skip on CPU.
# Builds the same backbone + probe training will use, then frees it.
from resource_limit import calibrate_peak_vram

JE_reg = False
COSREG = True
COS_WEIGHT = 0.1
COS_MARGIN = 0.5
# COS_TRAIN: loss is cos_reg_loss on the ref/alt embeddings. The linear head is not used.
# UPTRAIN: after COS_TRAIN, attach that head and train for UPSTEPS with the usual loss.
COS_TRAIN = False
UPTRAIN = False
UPSTEPS = 500
LORA = True
FP16 = True
PROBING = True
BATCH_SIZE = 64
if torch.cuda.is_available():
    backbone = AutoModelForMaskedLM.from_pretrained(MODEL_NAME, trust_remote_code=True)
    wrapper = _build_wrapper(
        backbone,
        LORA=LORA,
        lora_r=2,
        lora_alpha=2,
        lora_target_modules=(
            "query",
            "key",
            "value",
            "attention.output.dense",
        ),
        device=DEVICE,
        probing=PROBING,
        fp16=FP16,
    )
    train_mm = open_token_memmap(ENCODE_DIR / f"train_L{max_length}")
    seq_max = max(int(a.sum(axis=1).max()) for a in train_mm["seq_att"])
    je_loss = None
    if JE_reg:
        je_loss = lambda ref_emb, alt_emb: vicreg_loss(
            ref_emb, alt_emb, lambda_inv=25.0, mu_var=25.0, nu_cov=1.0, eps=1e-4
        )
    vram = calibrate_peak_vram(
        wrapper,
        batch_size=4,
        seq_max=seq_max,
        je_loss=je_loss,
        safety=0.6,
    )
    BATCH_SIZE = max(1, min(64, int(vram["suggested_batch_size"]))) #256 looks good
    print(
        f"VRAM calibrate → suggested_batch_size={BATCH_SIZE} "
        f"(seq_max={seq_max}, c_linear={vram['c_linear_mb']:.4f}, c_quad={vram['c_quad_mb']:.6f})"
    )
else:
    print("skip calibrate_peak_vram (no CUDA); BATCH_SIZE=", BATCH_SIZE)


# In[ ]:


# 27-run grid: lr x LoRA rank x cosine margin. Calls main() in this notebook.
# Each combo trains on the full training set and is scored once on the test set.
# Parent run in experiment nt-clinvar-sweep. Sort by test/roc_auc, test/overall_acc, or test/ce.
# Alpha equals rank so alpha/r stays 1.
# import gc
# import json
# import traceback
# from itertools import product

# LEARNING_RATES = (2e-3, 2.5e-3, 3e-3)
# LORA_RANKS = (2, 3, 4)
# COSINE_MARGINS = (0.6, 0.5, 0.4)
# SWEEP_BATCH_SIZE = 64
# SWEEP_MAX_STEPS = 650
# SWEEP_EXPERIMENT = "nt-clinvar-sweep"
# SUMMARY_PATH = OUTPUT_DIR / "sweep_summary.json"
# LORA_TARGETS = ("query", "key", "value", "attention.output.dense")

# for _name in ("wrapper", "backbone", "train_mm"):
#     if _name in globals():
#         del globals()[_name]
# if torch.cuda.is_available():
#     torch.cuda.empty_cache()

# grid = list(product(LEARNING_RATES, LORA_RANKS, COSINE_MARGINS))
# results = []
# SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
# print(
#     f"sweep | n={len(grid)} | batch_size={SWEEP_BATCH_SIZE} | "
#     f"max_steps={SWEEP_MAX_STEPS} | experiment={SWEEP_EXPERIMENT}"
# )

# for index, (lr, rank, margin) in enumerate(grid, start=1):
#     run_name = f"{index:02d}_lr{lr:.1e}_r{rank}_m{margin:.1f}"
#     print(
#         f"\n===== sweep {index}/27 | {run_name} | "
#         f"lr={lr:.1e} | lora_r={rank} | cos_margin={margin} ====="
#     )
#     try:
#         out = main(
#             batch_size=SWEEP_BATCH_SIZE,
#             max_steps=SWEEP_MAX_STEPS,
#             lr=lr,
#             warmup_steps=30,
#             weight_decay=1e-2,
#             JE_reg=JE_reg,
#             je_weight=1.0,
#             lambda_inv=25.0,
#             mu_var=25.0,
#             nu_cov=1.0,
#             vicreg_eps=1e-4,
#             COSREG=COSREG,
#             cos_weight=COS_WEIGHT,
#             cos_margin=margin,
#             COS_TRAIN=COS_TRAIN,
#             UPTRAIN=UPTRAIN,
#             up_steps=UPSTEPS,
#             LORA=LORA,
#             lora_r=rank,
#             lora_alpha=rank,
#             lora_target_modules=LORA_TARGETS,
#             probing=PROBING,
#             fp16=FP16,
#             seed=42,
#             device=DEVICE,
#             n_folds=10,
#             single_fold=True,
#             fold_id=0,
#             check_eval=False,
#             run_cv=False,
#             run_full_train=True,
#             run_test=True,
#             track=True,
#             experiment_name=SWEEP_EXPERIMENT,
#             run_name=run_name,
#         )
#         metrics = out["metrics"]
#         row = {
#             "index": index,
#             "run_name": run_name,
#             "lr": lr,
#             "lora_r": rank,
#             "lora_alpha": rank,
#             "cos_margin": margin,
#             "batch_size": SWEEP_BATCH_SIZE,
#             "max_steps": SWEEP_MAX_STEPS,
#             "status": "ok",
#             "overall_acc": metrics["overall_acc"],
#             "roc_auc": metrics["roc_auc"],
#             "ce": metrics["ce"],
#             "error": None,
#         }
#         print(
#             f"done {run_name} | test acc={row['overall_acc']:.4f} | "
#             f"auc={row['roc_auc']:.4f} | ce={row['ce']:.4f}"
#         )
#     except Exception:
#         err = traceback.format_exc()
#         print(err)
#         row = {
#             "index": index,
#             "run_name": run_name,
#             "lr": lr,
#             "lora_r": rank,
#             "lora_alpha": rank,
#             "cos_margin": margin,
#             "batch_size": SWEEP_BATCH_SIZE,
#             "max_steps": SWEEP_MAX_STEPS,
#             "status": "error",
#             "overall_acc": None,
#             "roc_auc": None,
#             "ce": None,
#             "error": err,
#         }
#     finally:
#         gc.collect()
#         if torch.cuda.is_available():
#             torch.cuda.empty_cache()
#         if mlflow.active_run() is not None:
#             mlflow.end_run()
#     results.append(row)
#     SUMMARY_PATH.write_text(json.dumps(results, indent=2))
#     print(f"wrote {SUMMARY_PATH}")

# ok = [r for r in results if r["status"] == "ok" and r["roc_auc"] is not None]
# ok.sort(key=lambda r: r["roc_auc"], reverse=True)
# print("\n===== sweep done =====")
# for r in ok:
#     print(
#         f"{r['run_name']} | auc={r['roc_auc']:.4f} | "
#         f"acc={r['overall_acc']:.4f} | ce={r['ce']:.4f}"
#     )
# failed = [r["run_name"] for r in results if r["status"] != "ok"]
# if failed:
#     print(f"failed: {failed}")

# Previous single run. Leave commented while the sweep above is the launch.
LORA_TARGETS = ("query", "key", "value", "attention.output.dense")
main(
    batch_size=BATCH_SIZE,
    max_steps=1000,
    lr=3e-3,
    warmup_steps=30,
    weight_decay=1e-2,
    JE_reg=JE_reg,
    je_weight=1.0,
    lambda_inv=25.0,
    mu_var=25.0,
    nu_cov=1.0,
    vicreg_eps=1e-4,
    COSREG=COSREG,
    cos_weight=COS_WEIGHT,
    cos_margin=COS_MARGIN,
    COS_TRAIN=COS_TRAIN,
    UPTRAIN=UPTRAIN,
    up_steps=UPSTEPS,
    LORA=LORA,
    lora_r=4,
    lora_alpha=4,
    lora_target_modules=LORA_TARGETS,
    probing=PROBING,
    fp16=FP16,
    seed=42,
    device=DEVICE,
    n_folds=10,
    single_fold=True,
    fold_id=0,
    check_eval=True,
    check_steps=100,
    run_cv=True,
    run_full_train=False,
    run_test=False,
    track=True,
    experiment_name="nt-clinvar",
)


# In[ ]:


# VRAM calibrate now runs in the cell above (before main).


# In[ ]:


import shutil
shutil.make_archive("/content/mlruns_export", "zip", str(OUTPUT_DIR / "mlruns"))
print("wrote /content/mlruns_export.zip")
#!ls -lh /content/mlruns_export.zip

#cd /Users/zhangyunfan/kaggle_competitions/DB_assignment
#mkdir -p mlruns_export_colab
#unzip "mlruns_export (17).zip" -d mlruns_export_colab
# MLFLOW_ALLOW_FILE_STORE=true mlflow ui --backend-store-uri /Users/zhangyunfan/kaggle_competitions/DB_assignment/mlruns_export_colab
# http://127.0.0.1:5000/


# In[ ]:


#utils for runpod
'''
    nano ~/.ssh/config
    Host runpod-h100
        HostName 213.181.105.225
        User root
        Port 16666
        IdentityFile ~/.ssh/id_ed25519
'''

'''
    # Step 1: Sync all necessary scripts from local MacBook project root
    cd /Users/zhangyunfan/kaggle_competitions
    rsync -avz --progress --relative \
    path_helper.py cache_data.py k_fold.py resource_accounting.py \
    DB_assignment/NT_main.ipynb \
    DB_assignment/experiment_tracker.py \
    DB_assignment/get_batch.py \
    DB_assignment/resource_limit.py \
    DB_assignment/resource_accounting.py \
    runpod-h100:/workspace/
'''

'''
    # Step 2: Sync pre-encoded training data memmaps to RunPod (2.5GB)
    rsync -avz --progress --partial \
    DB_assignment/encoded/ \
    runpod-h100:/workspace/DB_assignment/encoded/
'''

'''
    # Step 3: Run this also if you updated NT_main.py locally and want to push it
    rsync -avz --progress DB_assignment/NT_main.py runpod-h100:/workspace/DB_assignment/NT_main.py
'''

'''
    # Step 4: Login to the RunPod
    ssh runpod-h100
'''

'''
    # Step 5: Inside RunPod SSH terminal, execute the following setup sequence:
    python3 -m pip install --ignore-installed "datasets<3" pyfaidx peft mlflow scikit-learn matplotlib "transformers>=4.48,<5"
    python3 -m pip install "huggingface-hub>=0.34.0,<1.0" --upgrade
    python3 -m pip install torchvision --upgrade
    python3 -c "import transformers, datasets, mlflow, torchvision, peft; print('Everything is successfully installed and ready!')"
'''

'''
    # Step 6: Start persistent training inside a background tmux session
    cd /workspace/DB_assignment
    tmux new -s train
    python3 NT_main.py
'''

'''
    # Step 7: Retrieve MLflow results after training is complete
    rsync -avz --progress runpod-h100:/workspace/DB_assignment/outputs/mlruns/ /Users/zhangyunfan/kaggle_competitions/DB_assignment/outputs/mlruns/
    cd /Users/zhangyunfan/kaggle_competitions/DB_assignment
    MLFLOW_ALLOW_FILE_STORE=true mlflow ui --backend-store-uri /Users/zhangyunfan/kaggle_competitions/DB_assignment/outputs/mlruns --port 5001
    http://127.0.0.1:5001/
'''

