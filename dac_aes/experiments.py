import argparse
import hashlib
import json
import os
import shlex
import sys
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from cleanrl_utils.benchmark import autotag, git_info, run_commands, run_experiment


ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Job:
    run_id: str
    command: tuple
    output: Path
    steps: int


def load_manifest(protocol):
    """Load a protocol manifest and reject empty or duplicate run IDs."""
    path = Path(protocol)
    path = path if path.suffix == ".json" else ROOT / "experiments" / f"{protocol}.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    names = [row["run_id"] for row in document["runs"]]
    if not names or len(names) != len(set(names)):
        raise ValueError("Manifest run IDs must be nonempty and unique")
    return path.resolve(), document


def plan(protocol, *, session=None, run_ids=None, models=None, modes=None,
         seeds=None, episode_length=None, overrides=()):
    """Resolve selected manifest rows into Hydra commands without launching training."""
    path, document = load_manifest(protocol)
    selected = list(document["runs"])
    if session is not None:
        sessions = document.get("sessions")
        if isinstance(sessions, list):
            entry = next((row for row in sessions if row["session"] == session), None)
            if entry is None:
                raise ValueError(f"Unknown session {session}")
            members = entry["runs"]
            by_id = {row["run_id"]: row for row in selected}
            if len(members) != len(set(members)) or any(name not in by_id for name in members):
                raise ValueError("Session contains duplicate or unknown run IDs")
            selected = [by_id[name] for name in members]
        else:
            selected = [row for row in selected if row.get("session") == session]
    for field, values in (("run_id", run_ids), ("model", models), ("mode", modes), ("seed", seeds)):
        if values is not None:
            selected = [row for row in selected if row[field] in values]
    if run_ids and set(run_ids) - {row["run_id"] for row in selected}:
        raise ValueError("Requested run IDs are absent from the selected experiment/session")
    if episode_length is not None:
        selected = [row for row in selected if row.get("episode_length") == episode_length]
    if not selected:
        raise ValueError("No runs match the selection")
    protected = {"seed", "variant", "mode", "wandb_cfg.run_name", "env.episode_length"}
    if any(value.split("=", 1)[0].lstrip("+") in protected for value in overrides):
        raise ValueError("Select model, mode, seed and episode length through the manifest filters")
    config_name = document.get("config_name", document["protocol"].removeprefix("maze_"))
    jobs = []
    with initialize_config_dir(version_base="1.3", config_dir=str(ROOT / "configs")):
        base = compose(config_name=config_name)
        refined = base.variant.agent._target_.endswith("Refine")
        for row in selected:
            variant = ("refine/" if refined else "") + row["model"]
            values = []
            if row.get("episode_length") is not None:
                values.append(f"env.episode_length={row['episode_length']}")
            values += [f"mode={row['mode']}", f"variant={variant}", f"seed={row['seed']}",
                       f"wandb_cfg.run_name={row['run_id']}",
                       f"training.total_steps={row.get('steps', document.get('total_steps', base.training.total_steps))}"]
            values += list(overrides)
            cfg = compose(config_name=config_name, overrides=values)
            OmegaConf.resolve(cfg)
            output = Path(cfg.output_dir)
            if not output.is_absolute():
                output = ROOT / output
            output = output / cfg.mode.name / cfg.variant.name / f"seed_{cfg.seed}"
            command = (sys.executable, "-u", str(ROOT / "train.py"), "--config-name", config_name, *values)
            jobs.append(Job(row["run_id"], command, output.resolve(), int(cfg.training.total_steps)))
    if len({job.output for job in jobs}) != len(jobs):
        raise ValueError("Selected runs would write to the same output directory")
    return path, document, jobs


def execute(jobs, protocol, manifest_path, *, workers=1, ledger_root=None):
    """Run jobs with bounded workers and append batch/job status to JSONL."""
    if workers < 1:
        raise ValueError("workers must be positive")
    occupied = [str(job.output) for job in jobs if job.output.exists()]
    if occupied:
        raise FileExistsError("Output directories already exist: " + ", ".join(occupied))
    info = git_info(ROOT)
    tags = ",".join(filter(None, (os.environ.get("WANDB_TAGS", ""), autotag(ROOT))))
    env = {**os.environ, "WANDB_TAGS": tags}
    folder = Path(ledger_root) if ledger_root is not None else ROOT / "results" / "experiment_batches" / protocol
    folder.mkdir(parents=True, exist_ok=True)
    ledger = folder / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8] + ".jsonl")
    lock = threading.Lock()
    with ledger.open("x", encoding="utf-8") as log:
        def record(event, **values):
            """Append and flush one timestamped batch event under a thread lock."""
            row = {"event": event, "time": datetime.now(timezone.utc).isoformat(), **values}
            with lock:
                log.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                log.flush()

        record("batch_start", protocol=protocol, git=info, workers=workers,
               manifest=str(manifest_path), manifest_sha256=hashlib.sha256(Path(manifest_path).read_bytes()).hexdigest(),
               runs=[job.run_id for job in jobs])

        def run(job):
            """Execute one job and record success or failure without retrying it."""
            record("run_start", run_id=job.run_id, command=job.command, output=str(job.output), steps=job.steps)
            print(f"[{job.run_id}] {job.steps:,} steps", flush=True)
            try:
                result = run_experiment(job.command, cwd=ROOT, env=env, stream=True)
            except BaseException as error:
                record("run_failed", run_id=job.run_id, returncode=getattr(error, "returncode", None), error=str(error))
                raise
            record("run_finished", run_id=job.run_id, returncode=0)
            return result

        try:
            run_commands(jobs, workers=workers, runner=run)
        except BaseException:
            record("batch_failed")
            raise
        record("batch_finished", completed=len(jobs))
    return ledger


def run_session(protocol, session, *, workers=1, overrides=()):
    """Execute exactly one manifest session, sequentially by default."""
    path, document, jobs = plan(protocol, session=session, overrides=overrides)
    return execute(jobs, document["protocol"], path, workers=workers)


def main():
    """Parse launcher filters and print the plan unless --execute is supplied."""
    parser = argparse.ArgumentParser(description="CleanRL benchmark launcher for Hydra experiment manifests")
    parser.add_argument("--protocol", required=True, help="Protocol name or manifest JSON path")
    parser.add_argument("--session", type=int)
    parser.add_argument("--runs", nargs="+")
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--modes", nargs="+")
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--episode-length", type=int)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--override", action="append", default=[])
    parser.add_argument("--execute", action="store_true", help="Run jobs; otherwise print the plan only")
    args = parser.parse_args()
    path, document, jobs = plan(args.protocol, session=args.session, run_ids=args.runs,
                                models=args.models, modes=args.modes, seeds=args.seeds,
                                episode_length=args.episode_length, overrides=args.override)
    print(f"{document['protocol']}: {len(jobs)} runs, {sum(job.steps for job in jobs):,} steps")
    for job in jobs:
        print(shlex.join(job.command))
    if args.execute:
        print("Batch history:", execute(jobs, document["protocol"], path, workers=args.workers))


if __name__ == "__main__":
    main()
