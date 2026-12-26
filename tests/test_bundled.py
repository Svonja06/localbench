from pathlib import Path

import pytest

from localbench.sandbox import run_candidate
from localbench.tasks import load_tasks

ROOT = Path(__file__).resolve().parents[1]
TASKS = load_tasks()


def test_count_and_mix():
    assert len(TASKS) >= 10
    for d in ("easy", "medium", "hard"):
        assert sum(t.difficulty == d for t in TASKS) >= 3, d


@pytest.mark.parametrize("task", TASKS, ids=lambda t: t.id)
def test_reference_passes(task):
    assert f"def {task.entry_point}(" in task.reference_solution
    assert "from solution import" in task.test_code
    assert task.test_code.count("def test_") >= 3
    r = run_candidate(task.reference_solution, task.test_code, timeout_s=60)
    assert r.passed, r.output


@pytest.mark.parametrize("task", TASKS, ids=lambda t: t.id)
def test_stub_fails(task):
    stub = f"def {task.entry_point}(*args, **kwargs):\n    return None\n"
    assert not run_candidate(stub, task.test_code, timeout_s=60).passed


def test_docs_and_ci():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for s in ("# localbench", "## Quick start", "localbench run", "localbench serve"):
        assert s in readme, s
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "pytest" in ci
    assert "python-version" in ci
    assert "windows-latest" in ci
