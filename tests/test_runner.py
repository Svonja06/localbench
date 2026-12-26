import pytest

from localbench.errors import OllamaError
from localbench.gpu import GpuSample
from localbench.ollama_client import GenerationResult
from localbench.runner import RunSettings, run_benchmark
from localbench.sandbox import SandboxResult
from localbench.storage import Store
from localbench.tasks import task_from_dict


def task(i):
    return task_from_dict(
        {
            "id": i,
            "title": i,
            "difficulty": "easy",
            "prompt": f"do {i}",
            "entry_point": "f",
            "test_code": f"from solution import f\n# {i}\n",
            "reference_solution": "def f():\n    return 1\n",
        }
    )


class FakeClient:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def generate(self, model, prompt, **kw):
        self.calls.append((model, prompt, kw))
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return GenerationResult(
            model=model,
            text=r,
            prompt_tokens=5,
            completion_tokens=20,
            total_duration_s=1.0,
            load_duration_s=0.0,
            prompt_eval_duration_s=0.1,
            eval_duration_s=0.5,
        )


def sandbox_passing_if(marker, timed_out=False):
    calls = []

    def sb(code, test_code, timeout_s):
        calls.append((code, test_code, timeout_s))
        ok = marker in code and not timed_out
        return SandboxResult(
            passed=ok,
            exit_code=None if timed_out else (0 if ok else 1),
            timed_out=timed_out,
            duration_s=0.2,
            output="" if ok else "boom",
        )

    sb.calls = calls
    return sb


def gpu():
    return [GpuSample("G", 9000, 12282, 90, 70), GpuSample("H", 100, 200, 1, 30)]


@pytest.fixture
def store():
    s = Store(":memory:")
    yield s
    s.close()


def test_settings_to_dict():
    assert RunSettings().to_dict() == {
        "num_ctx": 8192,
        "temperature": 0.2,
        "think": False,
        "attempts": 1,
        "sandbox_timeout_s": 20.0,
        "num_predict": None,
    }


def test_basic_run(store):
    client = FakeClient(["```python\nGOOD = 1\n```", "```python\nBAD = 1\n```"])
    events = []
    sb = sandbox_passing_if("GOOD")
    rid = run_benchmark(
        client,
        store,
        ["m1"],
        [task("t1"), task("t2")],
        RunSettings(num_ctx=4096, temperature=0.1, sandbox_timeout_s=7.0),
        sandbox=sb,
        gpu_probe=gpu,
        progress=lambda kind, data: events.append((kind, data)),
        host="bench-host",
    )
    run = store.get_run(rid)
    assert run.status == "finished"
    assert run.models == ["m1"]
    assert run.task_ids == ["t1", "t2"]
    assert run.host == "bench-host"
    assert run.settings["num_ctx"] == 4096
    res = store.get_results(rid)
    assert [(r.task_id, r.passed, r.error) for r in res] == [("t1", True, ""), ("t2", False, "tests failed")]
    r0 = res[0]
    assert r0.code == "GOOD = 1\n"
    assert r0.completion_tokens == 20 and r0.prompt_tokens == 5
    assert r0.tokens_per_second == 40.0
    assert r0.gpu_mem_mb == 9000
    assert r0.gen_seconds == 1.0
    assert r0.test_seconds == 0.2
    assert res[1].output == "boom"
    assert sb.calls[0][1] == "from solution import f\n# t1\n"
    assert sb.calls[0][2] == 7.0
    model, prompt, kw = client.calls[0]
    assert model == "m1"
    assert "do t1" in prompt
    assert kw["num_ctx"] == 4096
    assert kw["temperature"] == 0.1
    assert kw["think"] is False
    assert kw["num_predict"] is None
    assert [k for k, _ in events] == ["run_started", "result", "result", "run_finished"]
    assert events[0][1] == {"run_id": rid, "models": ["m1"], "tasks": ["t1", "t2"]}
    assert events[1][1] == {"run_id": rid, "model": "m1", "task_id": "t1", "attempt": 1, "passed": True, "error": ""}
    assert events[-1][1] == {"run_id": rid, "status": "finished"}


def test_attempts_stop_after_pass(store):
    client = FakeClient(
        ["```python\nBAD\n```", "```python\nGOOD\n```", "```python\nBAD\n```", "```python\nBAD\n```"]
    )
    rid = run_benchmark(
        client,
        store,
        ["m1"],
        [task("t1"), task("t2")],
        RunSettings(attempts=2),
        sandbox=sandbox_passing_if("GOOD"),
        gpu_probe=lambda: [],
    )
    res = store.get_results(rid)
    assert [(r.task_id, r.attempt, r.passed) for r in res] == [
        ("t1", 1, False),
        ("t1", 2, True),
        ("t2", 1, False),
        ("t2", 2, False),
    ]
    assert res[0].gpu_mem_mb is None


def test_errors_recorded(store):
    client = FakeClient(
        [OllamaError("HTTP 404: model not found", status_code=404), "   ", "```python\nGOOD\n```"]
    )
    sb = sandbox_passing_if("GOOD")
    rid = run_benchmark(client, store, ["ghost", "m2", "m3"], [task("t1")], sandbox=sb, gpu_probe=lambda: [])
    res = store.get_results(rid)
    assert [(r.model, r.passed, r.error) for r in res] == [
        ("ghost", False, "HTTP 404: model not found"),
        ("m2", False, "no code in response"),
        ("m3", True, ""),
    ]
    assert len(sb.calls) == 1
    assert store.get_run(rid).status == "finished"


def test_timeout_error_label(store):
    client = FakeClient(["```python\nGOOD\n```"])
    rid = run_benchmark(
        client, store, ["m"], [task("t1")], sandbox=sandbox_passing_if("GOOD", timed_out=True), gpu_probe=lambda: []
    )
    (r,) = store.get_results(rid)
    assert r.passed is False
    assert r.timed_out is True
    assert r.error == "timeout"


def test_unexpected_exception_marks_failed(store):
    def sb(*args):
        raise RuntimeError("disk full")

    events = []
    with pytest.raises(RuntimeError):
        run_benchmark(
            FakeClient(["```python\nGOOD\n```"]),
            store,
            ["m"],
            [task("t1")],
            sandbox=sb,
            gpu_probe=lambda: [],
            progress=lambda kind, data: events.append((kind, data)),
        )
    run = store.list_runs()[0]
    assert run.status == "failed"
    assert events[-1] == ("run_finished", {"run_id": run.id, "status": "failed"})


def test_empty_inputs(store):
    with pytest.raises(ValueError):
        run_benchmark(FakeClient([]), store, [], [task("t1")])
    with pytest.raises(ValueError):
        run_benchmark(FakeClient([]), store, ["m"], [])
