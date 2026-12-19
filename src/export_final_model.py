"""Download the winning model from W&B and save the two files the app loads:
models/final_model.joblib and models/final_model_meta.json

Usage: python -m src.export_final_model dream-team-gradient-boosting v1
"""
import json
import shutil
import sys
from datetime import date
from pathlib import Path

import joblib
import wandb
from sklearn.metrics import average_precision_score

from src.features import CAT, NUM, RANDOM_STATE, get_split

ENTITY = "r-taleb-esi"
PROJECT = "paris2024-olympics"
MODELS = Path(__file__).resolve().parent.parent / "models"
METRICS = ["pr_auc", "roc_auc", "f1", "precision", "recall"]


def num(x):
    return float(x) if isinstance(x, (int, float)) else None


def main(name, version):
    art = wandb.Api().artifact(f"{ENTITY}/{PROJECT}/{name}:{version}", type="model")
    run = art.logged_by()
    g = (lambda k: run.summary.get(k)) if run else (lambda k: None)

    MODELS.mkdir(exist_ok=True)
    tmp = MODELS / "_download"
    art.download(root=str(tmp))
    files = list(tmp.glob("*.joblib"))
    if len(files) != 1:
        raise SystemExit(f"expected one .joblib file in the artifact, found {files}")
    dest = MODELS / "final_model.joblib"
    shutil.copy(files[0], dest)
    shutil.rmtree(tmp, ignore_errors=True)

    threshold = num(g("threshold")) or num((art.metadata or {}).get("threshold"))
    meta = {
        "model_name": name,
        "artifact": f"{ENTITY}/{PROJECT}/{name}:{art.version}",
        "run": run.name if run else None,
        "threshold": threshold,
        "val": {m: num(g(f"val_{m}")) for m in METRICS},
        "test": {m: num(g(f"test_{m}")) for m in METRICS},
        "test_positive_rate": num(g("baseline_pr_auc")),
        "features": {"categorical": CAT, "numeric": NUM},
        "target": "won_medal",
        "split": {"test_size": 0.2, "random_state": RANDOM_STATE},
        "exported": str(date.today()),
    }
    with open(MODELS / "final_model_meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    size_mb = dest.stat().st_size / 1e6
    print(f"\nsaved {dest.name}: {size_mb:.1f} MB")
    if size_mb > 10:
        print("  WARNING: bigger than 10 MB, see the large-file note.")
    print("threshold:", threshold)

    # Sanity check: reload the saved file and recompute the test PR-AUC
    model = joblib.load(dest)
    _, X_test, _, y_test = get_split()
    pr = average_precision_score(y_test, model.predict_proba(X_test)[:, 1])
    print(f"recomputed test PR-AUC: {pr:.3f} | logged in W&B: {g('test_pr_auc')}")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        raise SystemExit("usage: python -m src.export_final_model <artifact-name> <version>")
    main(sys.argv[1], sys.argv[2])