from __future__ import annotations
import json
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Mapping
import mlflow


def cuda_peak_mb(device) -> float:
    import torch
    return float(torch.cuda.max_memory_allocated(device) / (1024**2))


def reset_cuda_peak(device) -> None:
    import torch
    torch.cuda.reset_peak_memory_stats(device)


def classification_metrics(logits, labels, id2model, num_classes=None):
    """overall_acc, balanced_acc, acc_per_class, ce_per_class."""
    import torch.nn.functional as F

    num_classes = int(num_classes if num_classes is not None else logits.shape[-1])
    ce = F.cross_entropy(logits.float(), labels, reduction="none")
    pred = logits.argmax(dim=-1)
    overall_acc = float((pred == labels).float().mean().item())
    recalls = []
    acc_per_class = {}
    ce_per_class = {}
    for c in range(num_classes):
        mask = labels == c
        if not mask.any():
            continue
        # accuracy among true-class-c rows (= recall_c)
        acc_c = float((pred[mask] == c).float().mean().item())
        recalls.append(acc_c)
        name = id2model[c]
        acc_per_class[name] = acc_c
        ce_per_class[name] = float(ce[mask].mean().item())
    balanced_acc = float(sum(recalls) / len(recalls)) if recalls else 0.0
    return {
        "overall_acc": overall_acc,
        "balanced_acc": balanced_acc,
        "acc_per_class": acc_per_class,
        "ce_per_class": ce_per_class,
    }


# calculate per step time on GPU.
class StepTimer:
    def __init__(self, device: str):
        self.device = device

    def __enter__(self):
        import torch
        self.seconds = None
        self._end = torch.cuda.Event(enable_timing=True)
        self._start = torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize(self.device)
        self._start.record(torch.cuda.current_stream(self.device))
        return self

    def __exit__(self, *exc):
        import torch
        self._end.record(torch.cuda.current_stream(self.device))
        torch.cuda.synchronize(self.device)
        self.seconds = self._start.elapsed_time(self._end) / 1000.0
        return False


def _close_run(ctx, exc_type, exc, tb):
    # A stop keeps metrics already written and closes the run as finished.
    if exc_type is KeyboardInterrupt:
        ctx.__exit__(None, None, None)
        return False
    return ctx.__exit__(exc_type, exc, tb)


# ---- per-fold nested run ----

class FoldRun:
    def __init__(self, tracker: "ExperimentTracker", fold: int):
        self.tracker = tracker
        self.fold = int(fold)

    def __enter__(self):
        self._ctx = mlflow.start_run(run_name=f"fold_{self.fold}", nested=True)
        self._ctx.__enter__()
        return self

    def __exit__(self, exc_type, exc, tb):
        return _close_run(self._ctx, exc_type, exc, tb)

    #this is just a flat dict, used for eval on holdout ONLY.
    #dynamic steps are graphed in log_step.
    def record_eval(self, metrics: Mapping[str, Any]) -> None:
        mlflow.log_dict(dict(metrics), "holdout_metrics.json")

    def log_figure(self, fig, artifact_file: str) -> None:
        mlflow.log_figure(fig, artifact_file)

    def log_step(
        self,
        step: int,
        loss_components: Mapping[str, float],
        *,
        per_class_ce: Mapping[str, float] | None = None,
        acc_per_class: Mapping[str, float] | None = None,
        overall_acc: float | None = None,
        balanced_acc: float | None = None,
        lr: float | None = None,
        step_time_s: float | None = None,
        peak_vram_mb: float | None = None,
        extra_metrics: Mapping[str, float] | None = None,
    ) -> None:
        m = {f"loss/{k}": float(v) for k, v in loss_components.items() if v is not None}
        if per_class_ce:
            m.update({f"ce_class/{k}": float(v) for k, v in per_class_ce.items()})
        if acc_per_class:
            m.update({f"acc_class/{k}": float(v) for k, v in acc_per_class.items()})
        if overall_acc is not None:
            m["overall_acc"] = float(overall_acc)
        if balanced_acc is not None:
            m["balanced_acc"] = float(balanced_acc)
        if lr is not None:
            m["lr"] = float(lr)
        if step_time_s is not None:
            m["resource/step_time_s"] = float(step_time_s)
        if peak_vram_mb is not None:
            m["resource/peak_vram_mb"] = float(peak_vram_mb)
        if extra_metrics:
            m.update({k: float(v) for k, v in extra_metrics.items()})
        mlflow.log_metrics(m, step=int(step))


# ---- parent experiment ----
class ExperimentTracker:
    def __init__(
        self,
        experiment_name: str,
        *,
        out_dir: str | Path | None = None,
        run_name: str | None = None,
        params: Mapping[str, Any] | None = None,
        log=print,
    ):
        self.experiment_name = experiment_name
        self.out_dir = Path(out_dir or Path.cwd() / "outputs")
        self.run_name = run_name or experiment_name
        self.params = dict(params or {})
        self.log = log
        self._parent = None
        self.run_id: str | None = None

    @staticmethod
    def _as_param(v: Any) -> str:
        if isinstance(v, (str, int, float, bool)) or v is None:
            return str(v)
        return json.dumps(v, default=str)

    def __enter__(self):
        self.out_dir.mkdir(parents=True, exist_ok=True)
        mlruns_dir = self.out_dir / "mlruns"
        mlruns_dir.mkdir(parents=True, exist_ok=True)
        uri = mlruns_dir.resolve().as_uri()
        mlflow.set_tracking_uri(uri)
        mlflow.set_experiment(self.experiment_name)

        self._parent = mlflow.start_run(run_name=self.run_name)
        parent = self._parent.__enter__()
        self.run_id = parent.info.run_id

        if self.params:
            mlflow.log_params({k: self._as_param(v) for k, v in self.params.items()})
        self.log(f"MLflow {self.experiment_name} run={self.run_id} → {self.out_dir / 'mlruns'}")
        return self

    def __exit__(self, exc_type, exc, tb):
        if self._parent is None:
            return False
        if exc_type is KeyboardInterrupt:
            self.log("KeyboardInterrupt: MLflow run closed with metrics logged so far")
        return _close_run(self._parent, exc_type, exc, tb)

    @contextmanager
    def fold(self, fold: int) -> Iterator[FoldRun]:
        with FoldRun(self, fold) as fr:
            yield fr

    def log_resource(self, **kwargs) -> None:
        clean = {f"resource/{k}": float(v) for k, v in kwargs.items() if v is not None}
        if clean:
            mlflow.log_metrics(clean)

    def log_step(self, step, loss_components, **kwargs):
        # Same step logger as a nested fold, written onto this parent run.
        return FoldRun.log_step(self, step, loss_components, **kwargs)
