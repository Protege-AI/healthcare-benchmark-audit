"""Read-only checks for pinned datasets and official evaluator checkouts."""

from __future__ import annotations

import hashlib
from pathlib import Path
import subprocess


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def dataset_entries(lock: dict) -> list[dict]:
    return [value for key, value in lock.items() if key == "dataset" or key.endswith("_dataset")]


def verify_dataset(source: Path, dataset: dict) -> None:
    destination = source / "data" / dataset["file"]
    if not destination.is_file():
        raise RuntimeError(f"Dataset missing: {destination}")
    actual = sha256_file(destination)
    if actual != dataset["sha256"]:
        raise RuntimeError(f"Dataset checksum mismatch: {destination}: {actual} != {dataset['sha256']}")
    print(f"Verified {destination.name} ({actual})")


def git(checkout: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(checkout), *args], text=True).strip()


def verify_evaluator(source: Path, evaluator: dict) -> None:
    destination = source / "upstream_code"
    if not destination.exists():
        raise RuntimeError(f"Reference evaluator missing: {destination}")
    if not destination.is_dir():
        raise RuntimeError(f"Reference evaluator path is not a directory: {destination}")
    head = git(destination, "rev-parse", "HEAD")
    remote = git(destination, "remote", "get-url", "origin")
    changes = git(destination, "status", "--porcelain")
    if head != evaluator["revision"] or remote.removesuffix(".git") != evaluator["repository"].removesuffix(".git") or changes:
        raise RuntimeError(f"Reference evaluator revision, origin, or clean status mismatch: {destination}")
    if not (destination / evaluator["path"]).is_file():
        raise RuntimeError(f"Reference evaluator file missing: {evaluator['path']}")
    print(f"Verified evaluator {source.name} ({head})")
