"""Run and resume the fixed, paired photograph-group study, one process per fit series."""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
from hashlib import sha256
from importlib import import_module
import json
import os
from pathlib import Path
import platform
import signal
import subprocess
import sys
import time
from typing import NamedTuple


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "outputs" / "repeated-image-group-v0-3-5"
SINGLE = ROOT / "scripts" / "repeated_group_run.py"


class Job(NamedTuple):
    nfold: int
    repeat: int
    seed: int
    model: str

    @property
    def name(self) -> str:
        return f"k{self.nfold}-r{self.repeat:02d}-seed-{self.seed}-{self.model}"


def plan(models, seeds) -> list[Job]:
    # The first four full runs calibrate all four costs on the actual host.
    return [Job(k, r, seed, model) for r in range(1, 21) for seed in seeds
            for k in (5, 3) for model in models]


def stamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def save(path: Path, payload: dict) -> None:
    sibling = path.with_suffix(".json.tmp")
    sibling.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    sibling.replace(path)


def check_host() -> dict:
    if sys.version_info < (3, 11):
        raise RuntimeError("Python 3.11 or newer is required.")
    try:
        packages = {name: import_module(name).__version__
                    for name in ("numpy", "scipy", "pywt", "sklearn", "torch")}
    except ImportError as exc:
        raise RuntimeError(f"{exc}. Install dependencies with uv sync --locked --extra train.") from exc
    torch = import_module("torch")
    if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
        raise RuntimeError("CUDA unavailable. Check CUDA_VISIBLE_DEVICES, PyTorch and the GPU driver.")
    return {
        "python": sys.version, "executable": sys.executable, "platform": platform.platform(),
        "packages": packages, "cuda": torch.version.cuda,
        "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "devices": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
    }


def git(*args: str) -> str | None:
    try:
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def prepare(release: Path, root: Path):
    # Load training dependencies after status reporting is active. The release
    # loader verifies every manifest entry, including the 101 signal checksums.
    single = import_module("repeated_group_run")
    from mmdii.training.repeated_groups import SPLIT_PATH, split_digest

    indices = single.load_study(release)
    jobs = plan(single.MODELS, single.SEEDS)
    if (len(set(jobs)) != 240 or len(jobs) != 240
            or set(indices) != {job[:2] for job in jobs}):
        raise ValueError("Expected 40 partitions and 240 unique training runs.")
    configs = {}
    for job in jobs[:4]:
        index = indices[job[:2]]
        single.build_config(index, root / ".smoke" / job.name, job.seed, job.model, smoke=True)
        config = single.build_config(index, root / job.name, job.seed, job.model)
        configs[config.config_path.name] = sha256(config.config_path.read_text(encoding="utf-8").encode()).hexdigest()
    details = {
        "release": str(release), "artifacts_sha256": single.ARTIFACTS_SHA256,
        "training_sha256": single.training_digest(),
        "manifest_sha256": sha256((release / "dataset_manifest.json").read_bytes()).hexdigest(),
        "split_file": SPLIT_PATH.name, "split_sha256": split_digest(),
        "configs_sha256": configs, "partition_count": len(indices),
        "runs": len(jobs), "outer_folds": sum(job.nfold for job in jobs),
        "seeds": list(single.SEEDS), "models": list(single.MODELS),
    }
    return single, indices, jobs, details


def pending(single, indices, jobs, root: Path) -> list[Job]:
    expected = {job.name for job in jobs}
    unexpected = sorted(path.name for path in root.glob("k*-r*-seed-*") if path.name not in expected)
    if unexpected:
        raise ValueError(f"Unexpected training directories: {unexpected[:3]}")
    remaining = []
    for job in jobs:
        destination = root / job.name
        if destination.is_symlink() or (destination.exists() and not destination.is_dir()):
            raise ValueError(f"Expected a local training directory: {destination}")
        if (destination / ".complete").is_file():
            try:
                single.validate_result(indices[job[:2]], destination, *job[1:])
            except (ValueError, FileNotFoundError) as exc:
                print(f"Invalid result {job.name}: {exc}", flush=True)
            else:
                continue
        remaining.append(job)
    return remaining


def require_complete(single, indices, jobs, root: Path) -> None:
    missing = pending(single, indices, jobs, root)
    if missing:
        raise ValueError(f"{len(missing)} of {len(jobs)} runs incomplete or invalid, first: {missing[0].name}")
    print(f"Validated {len(jobs)} runs and {sum(job.nfold for job in jobs)} outer folds.", flush=True)


def launch(job: Job, release: Path, destination: Path, smoke: bool, lock_fd: int) -> None:
    destination.mkdir(parents=True, exist_ok=False)
    args = [sys.executable, "-u", str(SINGLE), "--release-dir", str(release),
            "--output-dir", str(destination), "--nfold", str(job.nfold),
            "--repeat", str(job.repeat), "--seed", str(job.seed), "--model", job.model]
    if smoke:
        args.append("--smoke")
    log_path = destination / "train.log"
    print(f"[{stamp()}] Starting {job.name}, log: {log_path}", flush=True)
    with log_path.open("x", encoding="utf-8") as log:
        result = subprocess.run(args, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                pass_fds=(lock_fd,))
    if result.returncode:
        raise RuntimeError(f"{job.name} exited with {result.returncode}. See {log_path}")


def eta(samples, jobs) -> int | None:
    seconds = 0.0
    for job in jobs:
        timings = samples.get((job.nfold, job.model))
        if not timings:
            return None
        seconds += sum(timings) / len(timings)
    return round(seconds)


def worker(release: Path, root: Path, lock_fd: int) -> None:
    session = f"{time.time_ns()}-{os.getpid()}"
    (root / "suite.pid").write_text(f"{os.getpid()}\n", encoding="utf-8")
    status = dict(pid=os.getpid(), started_at=stamp(), completed=0, total=240,
                  eta_seconds=None, current=None)

    def update(phase: str, **fields) -> None:
        status.update(status=phase, updated_at=stamp(), **fields)
        save(root / "status.json", status)

    try:
        update("preflight")
        print(f"[{stamp()}] Checking training environment, release and partitions", flush=True)
        environment = check_host()
        single, indices, jobs, details = prepare(release, root)
        metadata = dict(details, environment=environment, started_at=status["started_at"],
                        commit=git("rev-parse", "HEAD"),
                        source_changes=git("status", "--short", "--", "src", "configs", "scripts"))
        save(root / "run-metadata.json", metadata)
        remaining = pending(single, indices, jobs, root)
        done = len(jobs) - len(remaining)
        print(f"Validated {done} previous runs, {len(remaining)} remaining", flush=True)
        if remaining:
            smoke_root = root / ".smoke" / session
            smoke_root.mkdir(parents=True)
            save(smoke_root / "run-metadata.json", metadata)
            for job in jobs[:4]:
                update("smoke", current=job.name, completed=done)
                destination = smoke_root / job.name
                launch(job, release, destination, True, lock_fd)
                single.validate_result(indices[job[:2]], destination, *job[1:], smoke=True)

        samples = defaultdict(list)
        for i, job in enumerate(remaining):
            update("training", current=job.name, completed=done)
            destination = root / job.name
            if destination.exists():
                previous = root / ".quarantine" / session / job.name
                previous.parent.mkdir(parents=True, exist_ok=True)
                destination.rename(previous)
                print(f"Preserved incomplete run at {previous}", flush=True)
            start = time.monotonic()
            launch(job, release, destination, False, lock_fd)
            single.validate_result(indices[job[:2]], destination, *job[1:])
            elapsed = time.monotonic() - start
            samples[job.nfold, job.model].append(elapsed)
            done += 1
            seconds = eta(samples, remaining[i + 1:])
            estimate = "calibrating" if seconds is None else f"{seconds / 3600:.2f} h remaining"
            update("training", current=None, completed=done, eta_seconds=seconds)
            print(f"[{stamp()}] {done}/{len(jobs)} {job.name} in {elapsed:.1f} s, {estimate}", flush=True)

        update("validating", current=None, completed=done, eta_seconds=0)
        require_complete(single, indices, jobs, root)
        update("complete", finished_at=stamp())
    except BaseException as exc:
        update("failed", error=f"{type(exc).__name__}: {exc}", finished_at=stamp())
        raise


def stop(signum, frame) -> None:
    # Raising while blocked in subprocess.run also kills and waits for its child.
    raise InterruptedError(f"Stopped by signal {signum}.")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release-dir", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--lock-fd", type=int, help=argparse.SUPPRESS)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--dry-run", action="store_true", help="Verify the plan without training.")
    modes.add_argument("--validate-only", action="store_true", help="Verify all 240 formal runs.")
    args = parser.parse_args(argv)
    release, root = args.release_dir.resolve(), args.output_dir.resolve()
    if root.is_relative_to(release):
        parser.error("Keep outputs outside the release.")
    if args.dry_run or args.validate_only:
        single, indices, jobs, details = prepare(release, root)
        if args.dry_run:
            print(json.dumps(details, indent=2))
        else:
            require_complete(single, indices, jobs, root)
        return 0
    if os.name != "posix":
        parser.error("Launch the training suite on the Linux GPU host.")
    import fcntl

    root.mkdir(parents=True, exist_ok=True)
    lock_path = root / ".suite.lock"
    with (lock_path.open("a") if args.lock_fd is None else os.fdopen(args.lock_fd, "a")) as lock:
        if not os.path.samefile(lock.fileno(), lock_path):
            parser.error("The supplied lock does not belong to this output directory.")
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f"Suite already running in {root}")
        signal.signal(signal.SIGTERM, stop)
        signal.signal(signal.SIGINT, stop)
        worker(release, root, lock.fileno())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
