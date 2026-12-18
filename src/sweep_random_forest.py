import wandb
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from src.features import RANDOM_STATE, get_split
from src.train_random_forest import (CONFIG, ENTITY, PROJECT, best_threshold,
                                     build_pipeline, score)

SWEEP = {
    "method": "random",
    "metric": {"name": "val_pr_auc", "goal": "maximize"},
    "parameters": {
        "n_estimators": {"values": [100, 200, 300, 500]},
        "max_depth": {"values": [0, 5, 8, 12, 20]},          # 0 = no limit
        "min_samples_leaf": {"values": [1, 2, 3, 5, 10]},
        "min_category_count": {"values": [3, 5, 10, 20]},
    },
}


def train():
    run = wandb.init(tags=["random-forest", "sweep"])
    cfg = {**CONFIG, **dict(wandb.config)}
    if cfg["max_depth"] == 0:
        cfg["max_depth"] = None

    X_train, _, y_train, _ = get_split()      # test set is not used here
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    oof = cross_val_predict(build_pipeline(cfg), X_train, y_train, cv=cv,
                            method="predict_proba")[:, 1]
    thr = best_threshold(y_train, oof)
    wandb.log({**{f"val_{k}": v for k, v in score(y_train, oof, thr).items()},
               "threshold": thr})
    run.finish()


if __name__ == "__main__":
    sweep_id = wandb.sweep(SWEEP, entity=ENTITY, project=PROJECT)
    wandb.agent(sweep_id, function=train, entity=ENTITY, project=PROJECT, count=20)