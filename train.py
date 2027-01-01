from pathlib import Path

import hydra
from hydra.utils import to_absolute_path
from omegaconf import DictConfig

from dac_aes.algorithms import train


@hydra.main(version_base="1.3", config_path="configs", config_name="config")
def main(cfg: DictConfig):
    """Resolve the configured output directory and start the experiment."""
    output = Path(to_absolute_path(cfg.output_dir)) / cfg.mode.name / cfg.variant.name / f"seed_{cfg.seed}"
    train(cfg, output)


if __name__ == "__main__":
    main()
