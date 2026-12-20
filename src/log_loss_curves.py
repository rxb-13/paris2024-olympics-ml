"""Log the loss curves (train vs test log-loss per boosting stage) of the final model to W&B."""
from pathlib import Path

import joblib
import numpy as np
import wandb
from sklearn.metrics import log_loss

from src.features import get_split

ENTITY = "r-taleb-esi"
PROJECT = "paris2024-olympics"
MODELS = Path(__file__).resolve().parent.parent / "models"


def dense(x):
    return x.toarray() if hasattr(x, "toarray") else x


def main():
    pipe = joblib.load(MODELS / "final_model.joblib")
    pre, est = pipe[:-1], pipe[-1]
    print("final estimator:", type(est).__name__)
    if not hasattr(est, "staged_predict_proba"):
        raise SystemExit("this model has no staged predictions, so there is no loss curve to draw")

    X_train, X_test, y_train, y_test = get_split()
    Xtr, Xte = dense(pre.transform(X_train)), dense(pre.transform(X_test))
    train, test = [], []
    for p_tr, p_te in zip(est.staged_predict_proba(Xtr), est.staged_predict_proba(Xte)):
        train.append(log_loss(y_train, p_tr[:, 1], labels=[0, 1]))
        test.append(log_loss(y_test, p_te[:, 1], labels=[0, 1]))
    stages = list(range(1, len(train) + 1))
    best = int(np.argmin(test)) + 1

    run = wandb.init(entity=ENTITY, project=PROJECT, name="loss-curves-final-model",
                     job_type="diagnostics", tags=["loss-curve"],
                     config={"model": type(est).__name__, "n_stages": len(stages)})
    for s, a, b in zip(stages, train, test):
        run.log({"boosting_stage": s, "train_loss": a, "test_loss": b})
    run.log({"loss_curve": wandb.plot.line_series(
        xs=stages, ys=[train, test], keys=["train", "test"],
        title="Log-loss per boosting stage (final model)", xname="boosting stage")})
    run.summary["best_stage_on_test"] = best
    run.summary["final_test_loss"] = test[-1]
    run.finish()
    print(f"{len(stages)} stages | lowest test loss at stage {best} | final test loss {test[-1]:.3f}")


if __name__ == "__main__":
    main()