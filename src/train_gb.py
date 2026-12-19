"""Gradient Boosting for the Dream Team Predictor (does a team win a medal?).

Built to mirror src/train_random_forest.py so the two models are compared fairly:
same split (features.get_split), same preprocessing, same 5-fold CV on the
training set, same threshold rule and metric functions (imported from the RF file),
same W&B entity / project / metric names.

The only intended differences are the model itself and how imbalance is handled:
GradientBoostingClassifier has no class_weight, so it is fitted with balanced
sample weights instead (the same effect as class_weight="balanced").

Run from the repo root:
    python -m src.train_gb                       # uses CONFIG below
    python -m src.train_gb --baseline            # scikit-learn defaults (gb-baseline)
    python -m src.train_gb --sweep <sweep_id>    # picks the sweep's best config by itself
    python -m src.train_gb --register            # also link the model in the W&B registry
"""
import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import wandb
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.utils.class_weight import compute_sample_weight

from src.features import CAT, NUM, RANDOM_STATE, get_split
from src.train_random_forest import ENTITY, PROJECT, best_threshold, score

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

CONFIG = dict(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=3,
    subsample=0.8,
    min_samples_leaf=3,
    min_category_count=10,
)

# scikit-learn's own defaults: the untuned reference run (like rf-baseline).
BASELINE_CONFIG = dict(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=3,
    subsample=1.0,
    min_samples_leaf=1,
    min_category_count=10,   # keep equal to the value used by rf-baseline
)


def build_pipeline(cfg):
    # Preprocessing is identical to the Random Forest pipeline: keep them in sync.
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist",
                              min_frequency=cfg["min_category_count"]), CAT),
        ("num", SimpleImputer(strategy="median"), NUM),
    ])
    gb = GradientBoostingClassifier(
        n_estimators=int(cfg["n_estimators"]),
        learning_rate=float(cfg["learning_rate"]),
        max_depth=int(cfg["max_depth"]),
        subsample=float(cfg["subsample"]),
        min_samples_leaf=int(cfg["min_samples_leaf"]),
        random_state=RANDOM_STATE,
    )
    return Pipeline([("pre", pre), ("gb", gb)])


def fit_pipeline(pipe, X, y):
    """Fit with balanced sample weights to handle the ~81/19 class imbalance."""
    pipe.fit(X, y, gb__sample_weight=compute_sample_weight("balanced", y))
    return pipe


def cv_predict(cfg, X_train, y_train):
    """Out-of-fold probabilities from 5-fold CV on the training set only.

    Same StratifiedKFold settings as the RF script, so both models see identical folds.
    """
    oof = np.zeros(len(y_train))
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    for tr, va in cv.split(X_train, y_train):
        pipe = fit_pipeline(build_pipeline(cfg), X_train.iloc[tr], y_train.iloc[tr])
        oof[va] = pipe.predict_proba(X_train.iloc[va])[:, 1]
    return oof


def best_config_from_sweep(sweep_id):
    """Best trial of a finished sweep (highest val_pr_auc) -> a full config dict."""
    sweep = wandb.Api().sweep(f"{ENTITY}/{PROJECT}/{sweep_id}")
    runs = [r for r in sweep.runs if r.summary.get("val_pr_auc") is not None]
    if not runs:
        raise SystemExit(f"No finished runs with val_pr_auc found in sweep {sweep_id}")
    best = max(runs, key=lambda r: r.summary["val_pr_auc"])
    cfg = {**CONFIG, **{k: best.config[k] for k in CONFIG if k in best.config}}
    print(f"Best sweep run: {best.name} (val_pr_auc={best.summary['val_pr_auc']:.4f})")
    print("Using config:", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in cfg.items()})
    return cfg


def main(cfg=CONFIG, register=False, name="gb-tuned", baseline=False):
    X_train, X_test, y_train, y_test = get_split()
    suffix = "_baseline" if baseline else ""   # baseline never overwrites the tuned model

    run = wandb.init(
        entity=ENTITY, project=PROJECT, name=name,
        tags=["gradient-boosting", "dream-team"] + (["baseline"] if baseline else []),
        config={**cfg, "imbalance": "balanced sample_weight",
                "n_train": len(X_train), "n_test": len(X_test),
                "positive_rate": float(y_train.mean())},
    )

    # Validation: 5-fold cross-validation on the training set only
    oof = cv_predict(cfg, X_train, y_train)
    thr = best_threshold(y_train, oof)
    val = score(y_train, oof, thr)

    # Final fit and a single look at the test set
    pipe = build_pipeline(cfg)
    t0 = time.time()
    fit_pipeline(pipe, X_train, y_train)
    train_seconds = time.time() - t0
    test_proba = pipe.predict_proba(X_test)[:, 1]
    test = score(y_test, test_proba, thr)

    logged = {f"val_{k}": v for k, v in val.items()}
    logged.update({f"test_{k}": v for k, v in test.items()})
    logged.update({"threshold": thr, "train_seconds": train_seconds,
                   "baseline_pr_auc": float(y_test.mean())})
    wandb.log(logged)

    # Optional charts: a failure here should not lose the run
    try:
        names = pipe.named_steps["pre"].get_feature_names_out()
        imp = pipe.named_steps["gb"].feature_importances_
        top = sorted(zip(names, imp), key=lambda x: -x[1])[:15]
        table = wandb.Table(data=[[n, float(i)] for n, i in top],
                            columns=["feature", "importance"])
        wandb.log({
            "feature_importance": wandb.plot.bar(table, "feature", "importance",
                                                 title="Top 15 features"),
            "confusion_matrix": wandb.plot.confusion_matrix(
                y_true=y_test.tolist(),
                preds=(test_proba >= thr).astype(int).tolist(),
                class_names=["no medal", "medal"]),
        })
        print("\nTop features:")
        for n, i in top[:8]:
            print(f"  {n:40s} {i:.3f}")
    except Exception as e:
        print("Chart logging skipped:", e)

    # Save locally and as a W&B artifact
    MODELS_DIR.mkdir(exist_ok=True)
    model_path = MODELS_DIR / f"gradient_boosting{suffix}.joblib"
    joblib.dump(pipe, model_path)
    with open(MODELS_DIR / f"metrics_gradient_boosting{suffix}.json", "w") as f:
        json.dump({"val": val, "test": test, "threshold": thr,
                   "model": "gradient_boosting", "config": cfg}, f, indent=2)
    artifact = wandb.Artifact(f"dream-team-gradient-boosting{suffix}", type="model",
                              metadata={"test": test, "threshold": thr})
    artifact.add_file(str(model_path))
    run.log_artifact(artifact)

    if register:
        try:
            run.link_artifact(artifact, "model-registry/dream-team-classifier")
        except Exception as e:
            print("Registry link skipped:", e)

    print(f"\nPositive rate in test set (random-guess PR-AUC): {y_test.mean():.3f}")
    print("VAL :", {k: round(v, 3) for k, v in val.items()})
    print("TEST:", {k: round(v, 3) for k, v in test.items()})
    print("threshold:", round(thr, 3))
    wandb.finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", action="store_true",
                        help="run scikit-learn's default settings, logged as gb-baseline")
    parser.add_argument("--name", default=None, help="W&B run name (default: gb-tuned / gb-baseline)")
    parser.add_argument("--sweep", default=None,
                        help="sweep id: train with that sweep's best config (by val_pr_auc)")
    parser.add_argument("--register", action="store_true")
    a = parser.parse_args()
    if a.baseline:
        main(BASELINE_CONFIG, register=a.register, name=a.name or "gb-baseline", baseline=True)
    elif a.sweep:
        main(best_config_from_sweep(a.sweep), register=a.register, name=a.name or "gb-tuned")
    else:
        main(CONFIG, register=a.register, name=a.name or "gb-tuned")