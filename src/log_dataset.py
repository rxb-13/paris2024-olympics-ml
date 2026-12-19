from pathlib import Path

import wandb

ENTITY = "r-taleb-esi"
PROJECT = "paris2024-olympics"
DATA = Path(__file__).resolve().parent.parent / "data"

run = wandb.init(entity=ENTITY, project=PROJECT,
                 name="log-dataset", job_type="dataset-upload")
art = wandb.Artifact(
    "paris2024-data", type="dataset",
    description="Paris 2024 CSV files used by the Dream Team Predictor")
for name in ["teams", "medallists", "athletes"]:
    art.add_file(str(DATA / f"{name}.csv"))
run.log_artifact(art)
run.finish()