"""Sandbox runner for executing candidate code against tests."""
from __future__ import annotations

import copy
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass

MAX_OUTPUT_CHARS = 4000


@dataclass(frozen=True)
class SandboxResult:
    passed: bool
    exit_code: int | None
    timed_out: bool
    duration_s: float
    output: str


def run_candidate(code: str, test_code: str, timeout_s: float = 20.0, python: str | None = None) -> SandboxResult:
    """Run candidate code against pytest tests in a temp dir."""
    env = copy.deepcopy(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.pop("PYTEST_ADDOPTS", None)

    start = time.perf_counter()
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            with open(os.path.join(tmpdir, "solution.py"), "w", encoding="utf-8") as f:
                f.write(code)
            with open(os.path.join(tmpdir, "test_solution.py"), "w", encoding="utf-8") as f:
                f.write(test_code)

            cmd = [python or sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", "test_solution.py"]
            result = subprocess.run(
                cmd,
                cwd=tmpdir,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_s,
                env=env,
            )
        duration = time.perf_counter() - start
        output = result.stdout
        passed = result.returncode == 0
        exit_code = result.returncode
    except subprocess.TimeoutExpired as exc:
        duration = time.perf_counter() - start
        stdout = exc.stdout
        if isinstance(stdout, bytes):
            output = stdout.decode("utf-8", errors="replace")
        elif stdout is None:
            output = ""
        else:
            output = stdout
        output = output[-MAX_OUTPUT_CHARS:]
        return SandboxResult(False, None, True, duration, output)

    output = output[-MAX_OUTPUT_CHARS:]
    return SandboxResult(passed, exit_code, False, duration, output)
