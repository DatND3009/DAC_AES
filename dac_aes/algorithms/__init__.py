from importlib import import_module

from hydra.utils import get_class


def _training_module(cfg):
    """Resolve the training script from the configured agent's inheritance chain."""
    agent_type = get_class(cfg.variant.agent._target_)
    modules = {
        f"{__name__}.{name}"
        for name in ("sac", "sac_2018", "dac", "dac_dynamic_alpha",
                     "dac_dynamic_beta", "dac_dynamic_alpha_beta")
    }
    for base in agent_type.__mro__:
        if base.__module__ in modules:
            return import_module(base.__module__)
    raise ValueError(f"No training script for {cfg.variant.agent._target_}")


def train(cfg, output):
    """Dispatch one configured run to its algorithm script."""
    return _training_module(cfg).train(cfg, output)
