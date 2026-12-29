"""Download and verify pinned original benchmark datasets and evaluators."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
from benchmark_audit.benchmarks._sources import (  # noqa: E402
    dataset_entries, sha256_file, verify_dataset, verify_evaluator,
)


def fetch_dataset(source: Path, dataset: dict, verify_only: bool) -> None:
    destination = source / "data" / dataset["file"]
    expected = dataset["sha256"]
    if destination.is_file() or verify_only:
        return verify_dataset(source, dataset)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".part")
    url = dataset.get("url") or f"{dataset['repository']}/resolve/{dataset['revision']}/{dataset['file']}"
    try:
        with urllib.request.urlopen(url, timeout=60) as response, temporary.open("wb") as output:
            for block in iter(lambda: response.read(1024 * 1024), b""):
                output.write(block)
        actual = sha256_file(temporary)
        if actual != expected:
            raise RuntimeError(f"Downloaded dataset checksum mismatch: {actual} != {expected}")
        os.replace(temporary, destination)
        print(f"Verified {destination.name} ({actual})")
    finally:
        temporary.unlink(missing_ok=True)


def fetch_evaluator(source: Path, evaluator: dict, verify_only: bool) -> None:
    destination = source / "upstream_code"
    if not destination.exists() and not verify_only:
        temporary = source / "upstream_code.part"
        if temporary.exists():
            raise RuntimeError(f"Incomplete evaluator checkout exists: {temporary}")
        try:
            subprocess.run(["git", "clone", evaluator["repository"], str(temporary)], check=True)
            subprocess.run(["git", "-C", str(temporary), "checkout", "--detach", evaluator["revision"]], check=True)
            temporary.rename(destination)
        except BaseException:
            shutil.rmtree(temporary, ignore_errors=True)
            raise
    verify_evaluator(source, evaluator)


def fetch(benchmark: str, verify_only: bool) -> None:
    if not re.fullmatch(r"[a-z0-9][a-z0-9._-]*", benchmark):
        raise ValueError(f"Invalid benchmark name: {benchmark!r}")
    source = HERE / benchmark
    lock_path = source / "source.lock.json"
    if not lock_path.is_file():
        raise ValueError(f"No source lock for benchmark {benchmark!r}")
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    if "reference_evaluator" not in lock:
        # MedAgentBench v1 and v2 need a manual checkout and a Docker simulator.
        print(f"Skipping {benchmark}: set it up by hand from {lock_path.relative_to(HERE.parents[1])}")
        return
    for dataset in dataset_entries(lock):
        fetch_dataset(source, dataset, verify_only)
    fetch_evaluator(source, lock["reference_evaluator"], verify_only)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--benchmark", help="Fetch one pinned benchmark")
    group.add_argument("--all", action="store_true", help="Fetch every benchmark with a source lock")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    benchmarks = ([path.parent.name for path in sorted(HERE.glob("*/source.lock.json"))]
                  if args.all else [args.benchmark])
    for benchmark in benchmarks:
        fetch(benchmark, args.verify_only)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
