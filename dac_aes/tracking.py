from contextlib import nullcontext

from omegaconf import OmegaConf


ARTIFACT_TYPE = "maze-results"


def start_run(cfg):
    settings = cfg.wandb_cfg
    if settings.mode == "disabled":
        return nullcontext()

    import wandb

    return wandb.init(
        settings=wandb.Settings(base_url=settings.base_url),
        entity=settings.entity,
        project=settings.project,
        group=settings.group,
        name=settings.run_name,
        mode=settings.mode,
        config=OmegaConf.to_container(cfg, resolve=True),
        save_code=False,
    )


def log_metrics(run, row):
    pairs = {
        "env_step": row["step"],
    }
    for name in ("visited_cells", "phase_cells"):
        if name in row:
            pairs[f"exploration/{name}"] = row[name]
    if "phase" in row:
        pairs["exploration/door_index"] = row["phase"] + 1
    elif row.get("door") in ("A", "B", "C"):
        pairs["exploration/door_index"] = "ABC".index(row["door"]) + 1
    if row.get("first_crossing_steps") is not None:
        pairs["exploration/first_crossing_steps"] = row["first_crossing_steps"]
    for name, value in row.items():
        if name not in {"step", "visited_cells", "phase_cells", "door", "phase", "first_crossing_steps"}:
            pairs[name if name.startswith("aes/") else f"train/{name}"] = value
    run.log(pairs)


def upload_and_prune(run, output, settings):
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
