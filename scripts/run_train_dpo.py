import os
import sys
from pathlib import Path

# DPOTrainer refuses nn.DataParallel, which Trainer uses whenever a single
# process sees several GPUs (e.g. Kaggle T4 x2). Pin to one GPU unless the
# caller chose devices or launched under accelerate/torchrun.
if "LOCAL_RANK" not in os.environ:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.pretrained.train_dpo import train
from src.utils.config import load_config


def main():
    model_config = load_config(PROJECT_ROOT / "configs/fine_tuning.yaml")
    dpo_config = load_config(PROJECT_ROOT / "configs/dpo.yaml")
    train(model_config, dpo_config)


if __name__ == "__main__":
    main()
