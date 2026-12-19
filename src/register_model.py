"""Link a logged model artifact to the W&B Model Registry and give it the alias `production`.

Usage (from the repo root), pick the artifact of the WINNING model:
    python -m src.register_model dream-team-gradient-boosting
    python -m src.register_model dream-team-random-forest
Optional second argument: a version, e.g. v2 (default: latest).
"""
import sys

import wandb

ENTITY = "r-taleb-esi"
PROJECT = "paris2024-olympics"
REGISTRY_NAME = "dream-team-classifier"

# Newer W&B uses the "wandb-registry-model" registry, older servers use "model-registry".
TARGETS = [f"wandb-registry-model/{REGISTRY_NAME}", f"model-registry/{REGISTRY_NAME}"]


def main(name, version="latest"):
    art = wandb.Api().artifact(f"{ENTITY}/{PROJECT}/{name}:{version}", type="model")
    print("artifact:", art.name)
    print("metadata:", art.metadata)

    for target in TARGETS:
        try:
            art.link(target, aliases=["production"])
            print(f"\nLinked to {target} with alias 'production'.")
            return
        except Exception as e:  # noqa: BLE001
            print(f"  could not link to {target}: {e}")

    print("\nAutomatic linking failed on this server. Do it in the browser instead:")
    print("open the artifact page, click 'Link to registry', choose the Model registry,")
    print(f"create/select the collection '{REGISTRY_NAME}', then add the alias 'production'.")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("usage: python -m src.register_model <artifact-name> [version]")
    main(sys.argv[1], *(sys.argv[2:3] or ["latest"]))