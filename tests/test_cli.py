import io
import json

import pytest

from localbench.cli import main
from localbench.errors import OllamaError
from localbench.ollama_client import GenerationResult, ModelInfo
from localbench.storage import Store

TASK = {
    "id": "add-two",
    "title": "Add two numbers",
    "difficulty": "easy",
    "prompt": "Implement add(a, b) returning the sum.",
    "entry_point": "add",
    "test_code": "from solution import add\n\n\ndef test_add():\n    assert add(2, 3) == 5\n",
    "reference_solution": "def add(a, b):\n    return a + b\n",
    "tags": [],
}


class FakeClient:
    def __init__(self, cfg):
        self.cfg = cfg

    def list_models(self):
        return [ModelInfo("qwen3:8b", 5_200_000_000, "8.2B", "Q4_K_M", "qwen3")]

    def version(self):
        return "0.40.21"

    def generate(self, model, prompt, **kw):
        if model == "ghost":
            raise OllamaError("HTTP 404: model 'ghost' not found", status_code=404)
        return GenerationResult(model, "```python\ndef add(a, b):\n    return a + b\n```", 5, 20, 1.0, 0.0, 0.1, 0.5)

    def close(self):
        pass


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    monkeypatch.delenv("LOCALBENCH_DB", raising=False)
    tdir = tmp_path / "tasks"
    tdir.mkdir()
    (tdir / "add.json").write_text(json.dumps(TASK), encoding="utf-8")
    return {"db": str(tmp_path / "lb.db"), "tasks": str(tdir), "tmp": tmp_path}


def run(argv):
    out, err = io.StringIO(), io.StringIO()
    code = main(argv, client_factory=FakeClient, out=out, err=err)
    return code, out.getvalue(), err.getvalue()


def test_models(env):
    code, out, _ = run(["--db", env["db"], "models"])
    assert code == 0
    assert out == "qwen3:8b\t8.2B\tQ4_K_M\t5.2 GB\n"


def test_tasks(env):
    code, out, _ = run(["tasks", "--tasks-dir", env["tasks"]])
    assert code == 0
    assert out == "add-two\teasy\tAdd two numbers\n"


def test_run_report_history(env):
    db = env["db"]
    code, out, err = run(
        ["--db", db, "run", "--model", "qwen3:8b", "--model", "ghost", "--tasks-dir", env["tasks"], "--notes", "smoke"]
    )
    assert code == 0, err
    assert "[qwen3:8b] add-two attempt 1: PASS" in out
    assert "[ghost] add-two attempt 1: FAIL (HTTP 404: model 'ghost' not found)" in out
    assert "run 1 finished" in out
    assert "| 1 | qwen3:8b | 1/1 | 100.0% |" in out
    with Store(db) as s:
        r = s.get_run(1)
        assert r.notes == "smoke"
        assert r.status == "finished"
        assert r.models == ["qwen3:8b", "ghost"]

    code, out, _ = run(["--db", db, "report"])
    assert code == 0
    assert out.startswith("| Rank |")

    code, out, _ = run(["--db", db, "report", "1", "--format", "csv"])
    assert code == 0
    assert out.splitlines()[1].startswith("qwen3:8b,1,1,1.0,")

    code, out, _ = run(["--db", db, "report", "--format", "json"])
    assert code == 0
    assert json.loads(out)[0]["model"] == "qwen3:8b"

    code, out, _ = run(["--db", db, "history"])
    assert code == 0
    parts = out.strip().split("\t")
    assert parts[0] == "1"
    assert parts[1] == "finished"
    assert parts[3] == "qwen3:8b,ghost"
    assert parts[4] == "1 tasks"


def test_run_unknown_task_is_error(env):
    code, _, err = run(["--db", env["db"], "run", "--model", "m", "--task", "missing-id", "--tasks-dir", env["tasks"]])
    assert code == 2
    assert "error:" in err


def test_report_no_runs(env):
    code, _, err = run(["--db", env["db"], "report"])
    assert code == 1
    assert "no runs found" in err


def test_report_unknown_run(env):
    code, _, err = run(["--db", env["db"], "report", "42"])
    assert code == 1
    assert "run 42 not found" in err


def test_history_empty(env):
    code, out, _ = run(["--db", env["db"], "history"])
    assert code == 0
    assert out == "no runs yet\n"


def test_requires_subcommand():
    with pytest.raises(SystemExit) as ei:
        main([], client_factory=FakeClient, out=io.StringIO(), err=io.StringIO())
    assert ei.value.code == 2


def test_run_requires_model(env):
    with pytest.raises(SystemExit) as ei:
        main(["--db", env["db"], "run", "--tasks-dir", env["tasks"]], client_factory=FakeClient, out=io.StringIO(), err=io.StringIO())
    assert ei.value.code == 2


def test_config_flag(env):
    cfg = env["tmp"] / "c.toml"
    cfg.write_text("[localbench]\ndb_path = '" + env["db"] + "'\n", encoding="utf-8")
    code, out, _ = run(["--config", str(cfg), "history"])
    assert code == 0
    assert out == "no runs yet\n"
    bad = env["tmp"] / "bad.toml"
    bad.write_text("[localbench]\nnum_ctx = 1\n", encoding="utf-8")
    code, _, err = run(["--config", str(bad), "history"])
    assert code == 2
    assert "error:" in err
