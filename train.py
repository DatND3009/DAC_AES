from pathlib import Path

import hydra
from hydra.core.hydra_config import HydraConfig
from hydra.utils import to_absolute_path
from omegaconf import DictConfig

from dac_aes.training import train


@hydra.main(version_base="1.3", config_path="configs", config_name="config")
def main(cfg: DictConfig):
    output = Path(to_absolute_path(cfg.output_dir)) / cfg.drift.name / cfg.variant.name / f"seed_{cfg.seed}"
    if (HydraConfig.get().job.get("num") is not None
            and cfg.wandb_cfg.mode != "disabled" and cfg.wandb_cfg.run_id is not None):
        raise ValueError("Leave wandb_cfg.run_id unset for multirun so W&B assigns a unique ID per job")
    train(cfg, output)


if __name__ == "__main__":
    main()
