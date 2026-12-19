"""SHAP explanation of the final model -> models/shap_summary.png and the W&B run 'shap-final-model'."""
import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import shap
import wandb

from src.features import get_split

ENTITY = "r-taleb-esi"
PROJECT = "paris2024-olympics"
MODELS = Path(__file__).resolve().parent.parent / "models"


def dense(x):
    return x.toarray() if hasattr(x, "toarray") else np.asarray(x)


def medal_class(values):
    """SHAP values of the 'medal' class as a 2-D array."""
    if isinstance(values, list):
        return np.asarray(values[-1])
    values = np.asarray(values)
    return values[:, :, -1] if values.ndim == 3 else values


def main():
    pipe = joblib.load(MODELS / "final_model.joblib")
    meta = json.loads((MODELS / "final_model_meta.json").read_text())
    _, X_test, _, _ = get_split()

    pre, est = pipe[:-1], pipe[-1]
    X = dense(pre.transform(X_test))
    names = [n.split("__", 1)[-1] for n in pre.get_feature_names_out()]

    try:
        sv = medal_class(shap.TreeExplainer(est).shap_values(X))
    except Exception as e:  # noqa: BLE001
        print("TreeExplainer not usable, using the generic explainer:", e)
        background = shap.sample(X, 100, random_state=0)
        sv = shap.Explainer(lambda a: est.predict_proba(a)[:, 1], background)(X).values

    plt.figure()
    shap.summary_plot(sv, X, feature_names=names, max_display=15, show=False)
    out = MODELS / "shap_summary.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()

    importance = np.abs(sv).mean(axis=0)
    top = sorted(zip(names, importance), key=lambda t: -t[1])[:15]
    print("\nTop features (mean |SHAP|):")
    for n, i in top[:8]:
        print(f"  {n:35s} {i:.3f}")

    run = wandb.init(entity=ENTITY, project=PROJECT, name="shap-final-model",
                     job_type="explain", tags=["shap"],
                     config={"model": meta["model_name"], "artifact": meta["artifact"],
                             "n_explained": len(X)})
    run.log({"shap_summary": wandb.Image(str(out)),
             "shap_top_features": wandb.Table(
                 data=[[n, float(i)] for n, i in top],
                 columns=["feature", "mean_abs_shap"])})
    run.finish()
    print("\nsaved", out)


if __name__ == "__main__":
    main()