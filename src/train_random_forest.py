import json
import time
from pathlib import Path

import joblib
import numpy as np
import wandb
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (average_precision_score, f1_score,
                             precision_recall_curve, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src.features import CAT, NUM, RANDOM_STATE, get_split

ENTITY = "r-taleb-esi"
PROJECT = "paris2024-olympics"
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

CONFIG = dict(
    n_estimators=500,
    max_depth=5,
    min_samples_leaf=1,
    class_weight="balanced_subsample",
    min_category_count=10,
)


def build_pipeline(cfg):
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist",
                              min_frequency=cfg["min_category_count"]), CAT),
        ("num", SimpleImputer(strategy="median"), NUM),
    ])
    rf = RandomForestClassifier(
        n_estimators=cfg["n_estimators"],
        max_depth=cfg["max_depth"],
        min_samples_leaf=cfg["min_samples_leaf"],
        class_weight=cfg["class_weight"],
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )
    return Pipeline([("pre", pre), ("rf", rf)])


def best_threshold(y_true, proba):
    """Probability cut-off that maximises F1."""
    p, r, thr = precision_recall_curve(y_true, proba)
    f1 = 2 * p[:-1] * r[:-1] / np.clip(p[:-1] + r[:-1], 1e-9, None)
    return float(thr[np.argmax(f1)])


def score(y_true, proba, thr):
    pred = (proba >= thr).astype(int)
    return {
        "roc_auc": roc_auc_score(y_true, proba),
        "pr_auc": average_precision_score(y_true, proba),
        "f1": f1_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred),
    }


def main(cfg=CONFIG):
    X_train, X_test, y_train, y_test = get_split()

    run = wandb.init(
        entity=ENTITY, project=PROJECT, name="rf-tuned",
        tags=["random-forest", "dream-team"],
        config={**cfg, "n_train": len(X_train), "n_test": len(X_test),
                "positive_rate": float(y_train.mean())},
    )

    pipe = build_pipeline(cfg)

    # Validation: 5-fold cross-validation on the training set only
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    oof = cross_val_predict(pipe, X_train, y_train, cv=cv,
                            method="predict_proba")[:, 1]
    thr = best_threshold(y_train, oof)
    val = score(y_train, oof, thr)

    # Final fit and a single look at the test set
    t0 = time.time()
    pipe.fit(X_train, y_train)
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
        imp = pipe.named_steps["rf"].feature_importances_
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
    model_path = MODELS_DIR / "random_forest.joblib"
    joblib.dump(pipe, model_path)
    with open(MODELS_DIR / "metrics_random_forest.json", "w") as f:
        json.dump({"val": val, "test": test, "threshold": thr,
                   "model": "random_forest"}, f, indent=2)
    artifact = wandb.Artifact("dream-team-random-forest", type="model",
                              metadata={"test": test, "threshold": thr})
    artifact.add_file(str(model_path))
    run.log_artifact(artifact)

    print(f"\nPositive rate in test set (random-guess PR-AUC): {y_test.mean():.3f}")
    print("VAL :", {k: round(v, 3) for k, v in val.items()})
    print("TEST:", {k: round(v, 3) for k, v in test.items()})
    print("threshold:", round(thr, 3))
    wandb.finish()


if __name__ == "__main__":
    main()