from pathlib import Path

import hydra
from hydra.utils import to_absolute_path
from omegaconf import DictConfig

from dac_aes.training import train


@hydra.main(version_base="1.3", config_path="configs", config_name="config")
def main(cfg: DictConfig):
    output = Path(to_absolute_path(cfg.output_dir)) / cfg.drift.name / cfg.variant.name / f"seed_{cfg.seed}"
    train(cfg, output)


if __name__ == "__main__":
    main()
