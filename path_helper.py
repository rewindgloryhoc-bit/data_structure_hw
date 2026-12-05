from __future__ import annotations
from pathlib import Path
from types import SimpleNamespace
import kagglehub


MODEL_HANDLE = {
    "qwen": "qwen-lm/qwen-3/transformers/4b-base",
}


def _looks_like_model_dir(p: Path) -> bool:
    return p.is_dir() and (p / "config.json").exists()


def _first_data_dir(candidates: list[Path]) -> Path:
    for p in candidates:
        if (p / "train.csv").exists():
            return p
    raise FileNotFoundError("train.csv not found. Tried:\n" + "\n".join(str(p / "train.csv") for p in candidates))


def _first_model_dir(candidates: list[Path]) -> Path | None:
    for p in candidates:
        if _looks_like_model_dir(p):
            return p
    return None


# note: name is in format xxx-xxx-xxx
# local=True -> local computer run
def resolve_paths(name, model, format, local=True) -> SimpleNamespace:
    if local:
        cache = Path.home() / ".cache/kagglehub/models" / MODEL_HANDLE[model] / "1"
        if _looks_like_model_dir(cache):
            model_path = str(cache.resolve())
        else:
            model_path = kagglehub.model_download(MODEL_HANDLE[model])

        data_candidates = [
            Path.cwd() / "data",
            Path(f"/Users/zhangyunfan/kaggle_competitions/{name}/data"),
        ]
        data_dir = _first_data_dir(data_candidates)

    else:  # on Kaggle notebook
        handle = MODEL_HANDLE[model]  # e.g. qwen-lm/qwen-3/transformers/4b-base
        owner, slug, framework, variant = handle.split("/")
        model_candidates = [
            Path(f"/kaggle/input/{slug}/{framework}/{variant}/1"),
            Path(f"/kaggle/input/{owner}/{slug}/{framework}/{variant}/1"),
        ]
        found = _first_model_dir(model_candidates)
        model_path = str(found.resolve()) if found is not None else kagglehub.model_download(handle)

        data_candidates = [
            Path(f"/kaggle/input/competitions/{name}"),
            Path(f"/kaggle/input/{name}"),
        ]
        data_dir = _first_data_dir(data_candidates)

    out_dir = Path.cwd() / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoints"

    # Prefer next to train.csv; fall back to outputs if data_dir is read-only (Kaggle input).
    encode_path = data_dir / "encoded"
    try:
        encode_path.mkdir(parents=True, exist_ok=True)
        probe = encode_path / ".write_probe"
        probe.write_text("ok")
        probe.unlink()
    except OSError:
        encode_path = out_dir / "encoded"
        encode_path.mkdir(parents=True, exist_ok=True)

    if format == "parquet":
        submission_path = out_dir / "submission.parquet"
        sample_submission_path = data_dir / "sample_submission.parquet"
    else:
        submission_path = out_dir / "submission.csv"
        sample_submission_path = data_dir / "sample_submission.csv"

    print(f"data_dir={data_dir}")
    print(f"model_path={model_path}")
    print(f"out_dir={out_dir}")
    print(f"ckpt_dir={ckpt_dir}")
    print(f"encode_path={encode_path}")
    print(f"submission_path={submission_path}")
    print(f"sample_submission_path={sample_submission_path}")

    return SimpleNamespace(
        data_dir=data_dir,
        model_path=model_path,
        out_dir=out_dir,
        ckpt_dir=ckpt_dir,
        encode_path=encode_path,
        submission_path=submission_path,
        sample_submission_path=sample_submission_path,
    )
