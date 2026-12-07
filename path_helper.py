from __future__ import annotations
import os
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent
COLAB = Path("/content").exists()
KAGGLE = Path("/kaggle").exists() and not COLAB
# RunPod mounts a persistent volume at /workspace and sets RUNPOD_POD_ID.
RUNPOD = not (COLAB or KAGGLE) and (
    bool(os.environ.get("RUNPOD_POD_ID")) or Path("/workspace").is_dir()
)
WORKSPACE = Path("/workspace")
LOCAL = not (COLAB or KAGGLE or RUNPOD)

MODEL_HANDLE: dict[str, tuple[str, str]] = {
    "qwen": ("qwen-lm/qwen-3/transformers/4b-base", "kaggle"),
    "nucleotide-transformer": (
        "InstaDeepAI/nucleotide-transformer-v2-50m-multi-species",
        "huggingface",
    ),
}

def ensure_import_path(*extra: str | Path) -> Path:
    """Put ROOT (and optional extras) on sys.path for sibling imports."""
    for p in (ROOT, *extra):
        s = str(Path(p).resolve())
        if Path(s).is_dir() and s not in sys.path:
            sys.path.insert(0, s)
    return ROOT


def _looks_like_model_dir(p: Path) -> bool:
    return p.is_dir() and (p / "config.json").exists()


def _resolve_kaggle_model(handle: str) -> str:
    """Local cache → Kaggle input attach → kagglehub download."""
    import kagglehub

    if KAGGLE:
        parts = handle.split("/")
        if len(parts) != 4:
            raise ValueError(
                f"kaggle handle must be owner/slug/framework/variant, got {handle!r}"
            )
        owner, slug, framework, variant = parts
        for p in (
            Path(f"/kaggle/input/{slug}/{framework}/{variant}/1"),
            Path(f"/kaggle/input/{owner}/{slug}/{framework}/{variant}/1"),
        ):
            if _looks_like_model_dir(p):
                return str(p.resolve())
        return kagglehub.model_download(handle)

    cache = Path.home() / ".cache/kagglehub/models" / handle / "1"
    if _looks_like_model_dir(cache):
        return str(cache.resolve())
    return kagglehub.model_download(handle)


def _models_cache_root() -> Path:
    """Writable model snapshot root (Kaggle input is read-only)."""
    if KAGGLE:
        return Path("/kaggle/working/models")
    if RUNPOD:
        return WORKSPACE / "models"
    return ROOT / "models"


def _resolve_hf_model(repo_id: str) -> str:
    """Reuse local snapshot if present; else huggingface_hub.snapshot_download."""
    from huggingface_hub import snapshot_download

    local = _models_cache_root() / repo_id.replace("/", "--")
    if _looks_like_model_dir(local):
        return str(local.resolve())

    local.mkdir(parents=True, exist_ok=True)
    path = snapshot_download(repo_id=repo_id, local_dir=str(local))
    return str(Path(path).resolve())


def _kaggle_input_data_dir(name: str) -> Path:
    candidates = [
        Path(f"/kaggle/input/competitions/{name}"),
        Path(f"/kaggle/input/{name}"),
        Path(f"/kaggle/input/{name}/data"),
    ]
    for p in candidates:
        if not p.is_dir():
            continue
        if (
            (p / "train.csv").is_file()
            or (p / "dataset_dict.json").is_file()
            or any(p.glob("*/dataset_dict.json"))
        ):
            return p
    existing = [p for p in candidates if p.is_dir()]
    if existing:
        return existing[0]
    raise FileNotFoundError(
        "Kaggle data dir not found under /kaggle/input. Tried:\n"
        + "\n".join(str(p) for p in candidates)
    )


def resolve_model(model: str) -> tuple[str, str]:
    """Return (local_model_dir, source)."""
    if model not in MODEL_HANDLE:
        raise KeyError(f"unknown model {model!r}; known={sorted(MODEL_HANDLE)}")
    handle, source = MODEL_HANDLE[model]
    source = source.lower().strip()
    if source in ("huggingface", "hf"):
        return _resolve_hf_model(handle), "huggingface"
    if source == "kaggle":
        return _resolve_kaggle_model(handle), "kaggle"
    raise ValueError(f"unknown model source {source!r} for {model!r} (use kaggle|huggingface)")


def resolve_paths(name: str, model: str, format: str = "csv") -> SimpleNamespace:
    if KAGGLE:
        # Input is read-only; all artifacts go under /kaggle/working/<name>.
        project_root = Path("/kaggle/working") / name
        data_dir = _kaggle_input_data_dir(name)
        encode_dir = project_root / "encoded"
        ckpt_dir = project_root / "checkpoints"
        out_dir = project_root / "outputs"
        for d in (encode_dir, ckpt_dir, out_dir):
            d.mkdir(parents=True, exist_ok=True)
    else:  # Local, Colab, or RunPod
        base = WORKSPACE if RUNPOD else ROOT
        project_root = base / name
        data_dir = project_root / "data"
        encode_dir = project_root / "encoded"
        ckpt_dir = project_root / "checkpoints"
        out_dir = project_root / "outputs"
        for d in (data_dir, encode_dir, ckpt_dir, out_dir):
            d.mkdir(parents=True, exist_ok=True)

    model_path, model_source = resolve_model(model)

    if format == "parquet":
        submission_path = out_dir / "submission.parquet"
        sample_submission_path = data_dir / "sample_submission.parquet"
    else:
        submission_path = out_dir / "submission.csv"
        sample_submission_path = data_dir / "sample_submission.csv"

    print(f"KAGGLE={KAGGLE} | COLAB={COLAB} | RUNPOD={RUNPOD} | LOCAL={LOCAL}")
    print(f"project_root={project_root}")
    print(f"data_dir={data_dir}")
    print(f"model_path={model_path} (source={model_source})")
    print(f"out_dir={out_dir}")
    print(f"ckpt_dir={ckpt_dir}")
    print(f"encode_dir={encode_dir}")
    print(f"submission_path={submission_path}")
    print(f"sample_submission_path={sample_submission_path}")

    return SimpleNamespace(
        project_root=project_root,
        data_dir=data_dir,
        model_path=model_path,
        model_source=model_source,
        out_dir=out_dir,
        ckpt_dir=ckpt_dir,
        encode_path=encode_dir,  # alias used by base-llm-linear
        encode_dir=encode_dir,
        submission_path=submission_path,
        sample_submission_path=sample_submission_path,
    )
