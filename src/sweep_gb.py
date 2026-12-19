import wandb

from src.features import get_split
from src.train_gb import CONFIG, cv_predict
from src.train_random_forest import ENTITY, PROJECT, best_threshold, score

SWEEP = {
    "method": "random",
    "metric": {"name": "val_pr_auc", "goal": "maximize"},
    "parameters": {
        "n_estimators": {"values": [100, 200, 300, 500]},
        "learning_rate": {"distribution": "log_uniform_values", "min": 0.01, "max": 0.3},
        "max_depth": {"values": [2, 3, 4, 5, 6]},
        "subsample": {"distribution": "uniform", "min": 0.6, "max": 1.0},
        "min_samples_leaf": {"values": [1, 3, 5, 10]},
        "min_category_count": {"values": [3, 5, 10, 20]},
    },
}


def train():
    run = wandb.init(tags=["gradient-boosting", "sweep"])
    cfg = {**CONFIG, **dict(wandb.config)}

    X_train, _, y_train, _ = get_split()      # test set is not used here
    oof = cv_predict(cfg, X_train, y_train)
    thr = best_threshold(y_train, oof)
    wandb.log({**{f"val_{k}": v for k, v in score(y_train, oof, thr).items()},
               "threshold": thr})
    run.finish()


if __name__ == "__main__":
    sweep_id = wandb.sweep(SWEEP, entity=ENTITY, project=PROJECT)
    wandb.agent(sweep_id, function=train, entity=ENTITY, project=PROJECT, count=20)