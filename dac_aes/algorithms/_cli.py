import sys
from pathlib import Path

import hydra
from hydra.utils import to_absolute_path


def launch(train, default_variant):
    """Expose an algorithm script through the existing Hydra CLI and default variant."""
    if not any(arg.startswith(("variant=", "+variant=", "++variant=")) for arg in sys.argv[1:]):
        sys.argv.append(f"variant={default_variant}")

    @hydra.main(version_base="1.3", config_path=str(Path(__file__).resolve().parents[2] / "configs"), config_name="config")
    def main(cfg):
        """Resolve the configured output directory and start the experiment."""
        output = Path(to_absolute_path(cfg.output_dir)) / cfg.mode.name / cfg.variant.name / f"seed_{cfg.seed}"
        train(cfg, output)

    main()
