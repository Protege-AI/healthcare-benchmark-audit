"""Local, write-once storage for framework runs."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

from .benchmark import Benchmark


def _run_directory(run_id: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", run_id):
        raise ValueError("Use a single run ID starting with a letter or digit")

    # Even when invoked from experiments/, use the checkout's ignored runs/ tree.
    cwd = Path.cwd()
    root = next((p for p in (cwd, *cwd.parents)
                 if (p / "pyproject.toml").is_file() and (p / "src/benchmark_audit").is_dir()), cwd)
    directory = root / "runs" / "benchmark_audit" / run_id
    if directory.resolve() != directory:
        raise ValueError("Run directories cannot be symbolic links")
    return directory


class Run:
    """Create a new run, or reopen an existing one with read_only=True."""

    def __init__(self, run_id: str, *, read_only: bool = False):
        self._directory = _run_directory(run_id)
        self._read_only = read_only
        if read_only:
            if not self._directory.is_dir():
                raise FileNotFoundError(self._directory)
        else:
            self._directory.mkdir(mode=0o700, parents=True, exist_ok=False)

    @property
    def directory(self) -> Path:
        return self._directory

    def _new_file(self, name: str) -> Path:
        if self._read_only:
            raise PermissionError("This run was opened for reading only")
        path = self.directory / name
        if path.exists() or path.is_symlink():
            raise FileExistsError(path)
        return path

    @staticmethod
    def _write(path: Path, data: dict) -> None:
        # Expose only a complete file. link() fails if another writer got there first.
        with NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8") as temporary:
            json.dump(data, temporary, ensure_ascii=False, allow_nan=False, indent=2)
            temporary.write("\n")
            temporary.flush()
            os.link(temporary.name, path)

    def freeze_responses(self, benchmark: Benchmark) -> None:
        """Save the adapter's existing replies once. Never call the grader."""
        path = self._new_file("responses.json")
        rows = []
        for case in benchmark.load_cases():
            reply = benchmark.response_for(case)
            if reply is None:
                raise ValueError(f"No saved response for case {case.case_id!r}")
            # JSON object keys would convert integer case IDs to strings.
            rows.append({"case_id": case.case_id, "response": reply})
        self._write(path, {"responses": rows})

    def load_responses(self) -> dict:
        """Read frozen replies by ID without consulting a model or adapter."""
        data = json.loads((self.directory / "responses.json").read_text(encoding="utf-8"))
        replies = {}
        for row in data["responses"]:
            key = row["case_id"]
            if key in replies or row["response"] is None:
                raise ValueError(f"Invalid frozen response for case {key!r}")
            replies[key] = row["response"]
        return replies

    def save_results(self, results: dict) -> None:
        """Save a JSON-compatible report once, separately from the frozen replies."""
        self._write(self._new_file("results.json"), results)

    def load_results(self) -> dict:
        return json.loads((self.directory / "results.json").read_text(encoding="utf-8"))
