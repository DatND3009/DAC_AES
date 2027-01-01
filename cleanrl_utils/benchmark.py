import shlex
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed


def run_experiment(command, *, cwd=None, env=None, stream=False):
    """Run an argv/string command and raise on a nonzero exit; optionally stream output."""
    command_list = shlex.split(command) if isinstance(command, str) else list(command)
    print(f"running {shlex.join(command_list)}", flush=True)
    fd = subprocess.Popen(command_list, cwd=cwd, env=env,
                          stdout=None if stream else subprocess.PIPE,
                          stderr=None if stream else subprocess.PIPE)
    try:
        output, errors = fd.communicate()
    except BaseException:
        fd.terminate()
        fd.wait()
        raise
    if fd.returncode != 0:
        raise subprocess.CalledProcessError(fd.returncode, command_list, output=output, stderr=errors)
    return output.decode("utf-8").strip() if output is not None else ""


def git_info(cwd=None):
    """Return commit, tag and dirty status, or None-valued fields outside a Git repository."""
    def git(*args):
        """Run one local Git query with stderr suppressed."""
        return subprocess.check_output(["git", *args], cwd=cwd, stderr=subprocess.DEVNULL).decode("utf-8").strip()

    try:
        commit = git("rev-parse", "--verify", "HEAD")
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "tag": None, "dirty": None}
    try:
        tag = git("describe", "--tags")
    except subprocess.CalledProcessError:
        count = git("rev-list", "--count", "HEAD")
        short_hash = git("rev-parse", "--short", "HEAD")
        tag = f"no-tag-{count}-g{short_hash}"
    dirty = bool(git("status", "--porcelain"))
    return {"commit": commit, "tag": tag, "dirty": dirty}


def autotag(cwd=None):
    """Build the Git version and dirty tags passed to W&B."""
    info = git_info(cwd)
    return ",".join(value for value in (info["tag"], "dirty" if info["dirty"] else None) if value)


def run_commands(commands, workers=1, runner=run_experiment):
    """Execute jobs with bounded concurrency and propagate child or future failures."""
    if workers < 1:
        raise ValueError("workers must be positive")
    if workers == 1:
        return [runner(command) for command in commands]
    executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="cleanrl-benchmark-worker-")
    futures = {executor.submit(runner, command): index for index, command in enumerate(commands)}
    results = [None] * len(futures)
    try:
        for future in as_completed(futures):
            results[futures[future]] = future.result()
    except BaseException:
        for future in futures:
            future.cancel()
        raise
    finally:
        executor.shutdown(wait=True, cancel_futures=True)
    return results
