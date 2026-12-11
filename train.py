from pathlib import Path

import hydra
from hydra.core.hydra_config import HydraConfig
from hydra.utils import to_absolute_path
from omegaconf import DictConfig

from dac_aes.training import train


@hydra.main(version_base="1.3", config_path="configs", config_name="config")
def main(cfg: DictConfig):
    output = Path(to_absolute_path(cfg.output_dir)) / cfg.drift.name / cfg.variant.name / f"seed_{cfg.seed}"
    run_id = cfg.wandb.run_id
    job_num = HydraConfig.get().job.get("num")
    if job_num is not None and cfg.wandb.mode != "disabled":
        if run_id is not None:
            raise ValueError("Use wandb.run_prefix for a Hydra multirun")
        run_id = f"{cfg.wandb.run_prefix}_{job_num + 1:02d}"
    train(cfg, output, run_id)


if __name__ == "__main__":
    main()
