from __future__ import annotations

import json
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import joblib

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
LOCAL_MODEL = MODELS / "gradient_boosting.joblib"
LOCAL_METRICS = MODELS / "metrics_gradient_boosting.json"
REGISTRY_PATHS = [
    "wandb-registry-model/dream-team-classifier:production",  # newer W&B registries
    "model-registry/dream-team-classifier:production",        # older servers
]


@dataclass(frozen=True)
class LoadedModel:
    pipeline: object
    threshold: float
    source: str
    version: str | None = None


def _local_threshold() -> float | None:
    try:
        return float(json.loads(LOCAL_METRICS.read_text())["threshold"])
    except Exception:
        return None


def _from_registry() -> LoadedModel:
    import wandb

    api = wandb.Api(timeout=30)
    errors = []
    for path in REGISTRY_PATHS:
        try:
            art = api.artifact(path, type="model")
            folder = Path(art.download(root=str(MODELS / "registry")))
            pipeline = joblib.load(next(folder.glob("*.joblib")))
            thr = (art.metadata or {}).get("threshold")
            thr = float(thr) if thr is not None else (_local_threshold() or 0.5)
            return LoadedModel(pipeline, thr, f"W&B registry ({path})", getattr(art, "version", None))
        except Exception as e:  # noqa: BLE001
            errors.append(f"{path}: {type(e).__name__}: {e}")
    raise RuntimeError("; ".join(errors))


def _from_local(reason: str) -> LoadedModel:
    if not LOCAL_MODEL.exists():
        raise FileNotFoundError(
            f"No model available. W&B: {reason}. Local file {LOCAL_MODEL} is missing: "
            "run `python -m src.train_gb` first.")
    return LoadedModel(joblib.load(LOCAL_MODEL), _local_threshold() or 0.5,
                       f"local file models/{LOCAL_MODEL.name} ({reason})")


@lru_cache(maxsize=1)
def load_model() -> LoadedModel:
    if os.environ.get("MODEL_SOURCE", "").lower() == "local":
        return _from_local("MODEL_SOURCE=local")
    try:
        return _from_registry()
    except Exception as e:  # noqa: BLE001
        return _from_local(f"W&B registry unavailable: {str(e)[:120]}")
