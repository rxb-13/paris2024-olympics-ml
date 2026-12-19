"""Link a logged model artifact to the W&B Model Registry and give it the alias `production`.

Usage (from the repo root): the artifact name of the WINNING model and its version
    python -m src.register_model dream-team-gradient-boosting v1
"""
import sys

import wandb

ENTITY = "r-taleb-esi"
PROJECT = "paris2024-olympics"
REGISTRY_NAME = "dream-team-classifier"
ALIAS = "production"

# Newer W&B uses the "wandb-registry-model" registry, older servers use "model-registry".
TARGETS = [
    f"wandb-registry-model/{REGISTRY_NAME}",
    f"{ENTITY}/model-registry/{REGISTRY_NAME}",
    f"model-registry/{REGISTRY_NAME}",
]


def main(name, version):
    art = wandb.Api().artifact(f"{ENTITY}/{PROJECT}/{name}:{version}", type="model")
    run = art.logged_by()
    print("artifact:", art.name, "| aliases:", art.aliases)
    print("created by run:", run.name if run else "unknown")
    if run:
        for k in ("val_pr_auc", "test_pr_auc", "threshold"):
            print(f"  {k}: {run.summary.get(k)}")

    for target in TARGETS:
        try:
            art.link(target, aliases=[ALIAS])
            print(f"\nLinked to {target} with alias '{ALIAS}'.")
            return
        except Exception as e:  # noqa: BLE001
            print(f"  could not link to {target}: {e}")

    print("\nAutomatic linking failed on this server. Do it in the browser instead:")
    print("open the artifact version page, click 'Link to registry', choose the Model registry,")
    print(f"create/select the collection '{REGISTRY_NAME}', then add the alias '{ALIAS}'.")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        raise SystemExit("usage: python -m src.register_model <artifact-name> <version, e.g. v1>")
    main(sys.argv[1], sys.argv[2])