from __future__ import annotations

import os
import threading
import time

import numpy as np

ENTITY = "r-taleb-esi"
PROJECT = "paris2024-olympics"
MAX_ROWS = 500       # rows kept in the predictions table
MIN_FOR_DRIFT = 5    # predictions needed before drift is computed
COLUMNS = ["id", "time", "gender", "discipline", "country", "athletes", "coaches",
           "score", "label", "latency_ms", "feedback"]

_lock = threading.Lock()
_state = {"run": None, "failed": False, "n": 0, "fb_up": 0, "fb_total": 0,
          "rows": [], "scores": [], "ref": None, "ref_logged": False}


def _run():
    """Start the monitoring run on the first call. Returns None if W&B is not available."""
    if os.environ.get("MONITORING", "on").lower() == "off" or _state["failed"]:
        return None
    if _state["run"] is None:
        try:
            import wandb

            config = {}
            try:
                from src.model_loader import load_model
                m = load_model()
                config = {"model_source": m.source[:80], "model_version": m.version,
                          "threshold": m.threshold}
            except Exception:  # noqa: BLE001
                pass
            on_space = bool(os.environ.get("SPACE_ID"))  # set by Hugging Face Spaces
            _state["run"] = wandb.init(
                entity=ENTITY, project=PROJECT,
                name="app-monitoring-hf" if on_space else "app-monitoring-local",
                job_type="monitoring", tags=["monitoring", "hf-space" if on_space else "local"],
                config=config)
        except Exception as e:  # noqa: BLE001
            _state["failed"] = True
            print("W&B monitoring disabled:", type(e).__name__, str(e)[:120])
            return None
    return _state["run"]


def _reference():
    """Scores of the final model on the held-out test teams: what 'normal' looks like."""
    if _state["ref"] is None:
        from src.features import get_split
        from src.model_loader import load_model

        m = load_model()
        _, X_test, _, _ = get_split()
        scores = m.pipeline.predict_proba(X_test)[:, 1]
        _state["ref"] = {"scores": scores, "threshold": m.threshold,
                         "medal_rate": float((scores >= m.threshold).mean())}
    return _state["ref"]


def _psi(ref, live, bins=10):
    """Population stability index between the reference scores and the live scores."""
    edges = np.quantile(ref, np.linspace(0, 1, bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    edges = np.unique(edges)
    r = np.clip(np.histogram(ref, edges)[0] / len(ref), 1e-4, None)
    l = np.clip(np.histogram(live, edges)[0] / len(live), 1e-4, None)
    return float(np.sum((l - r) * np.log(l / r)))


def _drift(wandb):
    live = np.array(_state["scores"])
    if len(live) < MIN_FOR_DRIFT:
        return {}
    try:
        from scipy.stats import ks_2samp

        ref = _reference()
        out = {
            "drift/score_psi": _psi(ref["scores"], live),
            "drift/score_ks": float(ks_2samp(ref["scores"], live).statistic),
            "drift/mean_score_live": float(live.mean()),
            "drift/mean_score_reference": float(ref["scores"].mean()),
            "drift/medal_rate_live": float((live >= ref["threshold"]).mean()),
            "drift/medal_rate_reference": ref["medal_rate"],
        }
        if not _state["ref_logged"]:
            out["reference/score_hist"] = wandb.Histogram(ref["scores"])
            _state["ref_logged"] = True
        return out
    except Exception as e:  # noqa: BLE001
        print("drift metrics skipped:", type(e).__name__, str(e)[:100])
        return {}


def log_prediction(features: dict, score: float, label: str, latency_ms: float):
    """Called by the AI tab after each prediction. Returns an id used later for the feedback."""
    with _lock:
        run = _run()
        _state["n"] += 1
        pred_id = _state["n"]
        if run is None:
            return pred_id
        import wandb

        row = [pred_id, time.strftime("%H:%M:%S"), features.get("team_gender"),
               features.get("discipline"), features.get("country_code"),
               features.get("num_athletes"), features.get("num_coaches"),
               round(float(score), 4), label, round(float(latency_ms), 1), None]
        _state["rows"] = (_state["rows"] + [row])[-MAX_ROWS:]
        _state["scores"].append(float(score))
        payload = {
            "pred/count": pred_id,
            "pred/score": float(score),
            "pred/medal": int(label == "medal"),
            "pred/latency_ms": float(latency_ms),
            "pred/num_athletes": features.get("num_athletes"),
            "pred/num_coaches": features.get("num_coaches"),
            "pred/score_hist": wandb.Histogram(np.array(_state["scores"])),
            "pred/table": wandb.Table(columns=COLUMNS, data=_state["rows"]),
        }
        payload.update(_drift(wandb))
        run.log(payload)
        return pred_id


def log_feedback(pred_id, thumbs_up: bool):
    """Called when the user presses thumbs up or down."""
    with _lock:
        run = _run()
        _state["fb_total"] += 1
        _state["fb_up"] += int(bool(thumbs_up))
        if run is None:
            return
        import wandb

        for row in _state["rows"]:
            if row[0] == pred_id:
                row[-1] = "up" if thumbs_up else "down"
        run.log({
            "feedback/thumbs_up": int(bool(thumbs_up)),
            "feedback/total": _state["fb_total"],
            "feedback/positive_rate": _state["fb_up"] / _state["fb_total"],
            "pred/table": wandb.Table(columns=COLUMNS, data=_state["rows"]),
        })