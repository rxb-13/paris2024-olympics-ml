from __future__ import annotations

import json
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import joblib

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
ENTITY = "r-taleb-esi"

# The registered winner, exported by src/export_final_model.py (committed to Git).
FINAL_MODEL = MODELS / "final_model.joblib"
FINAL_META = MODELS / "final_model_meta.json"
# Older fallback written by `python -m src.train_gb`.
LOCAL_MODEL = MODELS / "gradient_boosting.joblib"
LOCAL_METRICS = MODELS / "metrics_gradient_boosting.json"

REGISTRY_PATHS = [
    "wandb-registry-model/dream-team-classifier:production",      # newer W&B registries
    f"{ENTITY}/model-registry/dream-team-classifier:production",  # older servers, with entity
    "model-registry/dream-team-classifier:production",            # older servers, short form
]


@dataclass(frozen=True)
class LoadedModel:
    pipeline: object
    threshold: float
    source: str
    version: str | None = None


def _threshold_from(path: Path) -> float | None:
    try:
        return float(json.loads(path.read_text())["threshold"])
    except Exception:
        return None


def _local_threshold() -> float | None:
    return _threshold_from(FINAL_META) or _threshold_from(LOCAL_METRICS)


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
    if FINAL_MODEL.exists():
        meta = {}
        try:
            meta = json.loads(FINAL_META.read_text())
        except Exception:
            pass
        version = str(meta.get("artifact", "")).rsplit(":", 1)[-1] or None
        print("Using the local model file:", reason)  # the reason stays in the terminal
        return LoadedModel(joblib.load(FINAL_MODEL), _local_threshold() or 0.5,
                           f"exported copy of the registered model ({FINAL_MODEL.name})", version)
        
    if LOCAL_MODEL.exists():
        return LoadedModel(joblib.load(LOCAL_MODEL), _local_threshold() or 0.5,
                           f"local file models/{LOCAL_MODEL.name} ({reason})")
    raise FileNotFoundError(
        f"No model available. W&B: {reason}. Neither {FINAL_MODEL.name} nor {LOCAL_MODEL.name} is in "
        "the models folder: run `python -m src.export_final_model dream-team-gradient-boosting v1`.")


@lru_cache(maxsize=1)
def load_model() -> LoadedModel:
    if os.environ.get("MODEL_SOURCE", "").lower() == "local":
        return _from_local("MODEL_SOURCE=local")
    try:
        return _from_registry()
    except Exception as e:  # noqa: BLE001
        return _from_local(f"W&B registry unavailable: {str(e)[:120]}")