import hashlib
import os
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

from omegaconf import OmegaConf

from cleanrl_utils import CLEANRL_COMMIT
from cleanrl_utils.benchmark import git_info


ARTIFACT_TYPE = "maze-results"
ROOT = Path(__file__).resolve().parents[1]
SOURCE = ContextVar("experiment_source", default=None)


def source_files():
    """List source and config files eligible for the W&B code snapshot."""
    paths = [ROOT / "train.py", ROOT / "requirements.txt", ROOT / "LICENSE"]
    for folder in ("dac_aes", "inspection", "configs", "cleanrl_utils"):
        paths.extend(path for path in (ROOT / folder).rglob("*") if path.suffix in (".py", ".yaml"))
    return sorted(path for path in paths if path.is_file())


def source_metadata():
    """Return cached Git provenance and SHA-256 hashes of the source files."""
    source = SOURCE.get()
    if source is not None:
        return source
    return {"git": git_info(ROOT), "cleanrl_commit": CLEANRL_COMMIT,
            "sha256": {path.relative_to(ROOT).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
                       for path in source_files()}}


@contextmanager
def start_run(cfg):
    """Open configured W&B tracking, cache provenance and yield None when disabled."""
    settings = cfg.wandb_cfg
    options = cfg.get("tracking", {})
    resolved = OmegaConf.to_container(cfg, resolve=True)
    source = source_metadata()
    token = SOURCE.set(source)
    try:
        if settings.mode == "disabled":
            yield None
        else:
            import wandb

            tags = [tag for tag in os.environ.get("WANDB_TAGS", "").split(",") if tag]
            if options.get("autotag", True):
                tags += [value for value in (source["git"]["tag"], "dirty" if source["git"]["dirty"] else None) if value]
            with wandb.init(settings=wandb.Settings(base_url=settings.base_url), entity=settings.entity,
                            project=settings.project, group=settings.group, name=settings.run_name,
                            mode=settings.mode, config={**resolved, "source": source},
                            tags=list(dict.fromkeys(tags)) or None, save_code=False) as run:
                if options.get("save_code", False):
                    allowed = {path.resolve() for path in source_files()}
                    run.log_code(root=str(ROOT), include_fn=lambda path: Path(path).resolve() in allowed)
                yield run
    finally:
        SOURCE.reset(token)


def log_metrics(run, row):
    """Log the existing metric names against env_step; ignore disabled W&B runs."""
    if run is None:
        return
    pairs = {
        "env_step": row["step"],
    }
    for name in ("visited_cells", "phase_cells"):
        if name in row:
            pairs[f"exploration/{name}"] = row[name]
    if "noise_phase" in row:
        pairs["exploration/noise_index"] = row["noise_phase"] + 1
    elif "phase" in row:
        pairs["exploration/door_index"] = row["phase"] + 1
    elif row.get("door") in ("A", "B", "C"):
        pairs["exploration/door_index"] = "ABC".index(row["door"]) + 1
    if row.get("first_crossing_steps") is not None:
        pairs["exploration/first_crossing_steps"] = row["first_crossing_steps"]
    for name, value in row.items():
        if name not in {"step", "visited_cells", "phase_cells", "door", "phase", "noise_phase", "first_crossing_steps"}:
            pairs[name if name.startswith("aes/") else f"train/{name}"] = value
    run.log(pairs)


def upload_and_prune(run, output, settings):
    """Upload the run-owned result artifact and prune only its older versions."""
    import wandb

    collection = f"{run.id}-results"
    artifact = wandb.Artifact(collection, type=ARTIFACT_TYPE)
    for filename in ("run.json", "summary.json", "coverage.jsonl", "actor.pt"):
        artifact.add_file(str(output / filename))
    for filename in ("visited_cells.npy", "episodes.jsonl", "events.jsonl"):
        if (output / filename).exists():
            artifact.add_file(str(output / filename))
    for snapshot in sorted(output.glob("visits_*.npz")):
        artifact.add_file(str(snapshot))

    logged = run.log_artifact(artifact, aliases=["latest"])
    if settings.mode == "offline":
        return
    committed = logged.wait()
    if committed.state != "COMMITTED":
        raise RuntimeError(f"Artifact upload is not committed: {committed.state}")

    # Delete only older source versions of this run-owned collection. A newer
    # version from a concurrent writer is never a candidate for this cleanup.
    path = committed.source_qualified_name.rsplit(":", 1)[0]
    expected_path = f"{run.entity}/{run.project}/{collection}"
    if path != expected_path:
        raise RuntimeError(f"Unexpected artifact collection: {path}")
    version = int(committed.source_version.removeprefix("v"))
    api = wandb.Api(overrides={"base_url": settings.base_url})
    versions = list(api.artifacts(type_name=ARTIFACT_TYPE, name=path))
    if not any(item.id == committed.id for item in versions):
        raise RuntimeError(f"Committed artifact is not yet visible in {path}")
    older = [item for item in versions
             if not item.is_link and item.source_qualified_name.rsplit(":", 1)[0] == path
             and int(item.source_version.removeprefix("v")) < version]
    for item in older:
        item.delete(delete_aliases=True)
    print(f"W&B: saved {committed.source_qualified_name}, deleted {len(older)} older version(s)", flush=True)
