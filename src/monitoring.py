from __future__ import annotations

import os
import threading
import time

ENTITY = "r-taleb-esi"
PROJECT = "paris2024-olympics"
MAX_ROWS = 500  # rows kept in the predictions table
COLUMNS = ["id", "time", "gender", "discipline", "country", "athletes", "coaches",
           "score", "label", "latency_ms", "feedback"]

_lock = threading.Lock()
_state = {"run": None, "failed": False, "n": 0, "fb_up": 0, "fb_total": 0, "rows": []}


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
            _state["run"] = wandb.init(entity=ENTITY, project=PROJECT, name="app-monitoring",
                                       job_type="monitoring", tags=["monitoring"], config=config)
        except Exception as e:  # noqa: BLE001
            _state["failed"] = True
            print("W&B monitoring disabled:", type(e).__name__, str(e)[:120])
            return None
    return _state["run"]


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
        run.log({
            "pred/count": pred_id,
            "pred/score": float(score),
            "pred/medal": int(label == "medal"),
            "pred/latency_ms": float(latency_ms),
            "pred/num_athletes": features.get("num_athletes"),
            "pred/num_coaches": features.get("num_coaches"),
            "pred/table": wandb.Table(columns=COLUMNS, data=_state["rows"]),
        })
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