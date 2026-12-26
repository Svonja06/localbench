import json

from localbench.report import ModelSummary, render_csv, render_json, render_markdown, summarize
from localbench.storage import ResultRecord


def rr(i, model, task, passed, tps=0.0, ct=0, gen=1.0, gpu=None, attempt=1):
    return ResultRecord(
        id=i,
        run_id=1,
        model=model,
        task_id=task,
        attempt=attempt,
        passed=passed,
        timed_out=False,
        error="",
        completion_tokens=ct,
        prompt_tokens=0,
        tokens_per_second=tps,
        gen_seconds=gen,
        test_seconds=0.1,
        gpu_mem_mb=gpu,
        code="",
        output="",
        created_at="2026-12-12T10:00:00+00:00",
    )


RESULTS = [
    rr(1, "slow", "t1", True, 10.0, 100, 2.0, 8000),
    rr(2, "slow", "t2", False, 20.0, 100, 4.0, 9000),
    rr(3, "slow", "t2", True, 30.0, 100, 3.0, None, attempt=2),
    rr(4, "fast", "t1", True, 50.0, 200, 1.0),
    rr(5, "fast", "t2", True, 0.0, 0, 1.5),
    rr(6, "zero", "t1", False, 0.0, 0, 0.5),
]


def test_summarize():
    s = summarize(RESULTS)
    assert [x.model for x in s] == ["fast", "slow", "zero"]
    assert s[0] == ModelSummary("fast", 2, 2, 1.0, 50.0, 1.25, 200, None)
    assert s[1] == ModelSummary("slow", 2, 2, 1.0, 20.0, 3.0, 300, 9000)
    assert s[2] == ModelSummary("zero", 1, 0, 0.0, 0.0, 0.5, 0, None)


def test_summarize_empty():
    assert summarize([]) == []


def test_pass_rate_rounding_and_name_tiebreak():
    rs = [
        rr(1, "b", "t1", True),
        rr(2, "b", "t2", True),
        rr(3, "b", "t3", False),
        rr(4, "a", "t1", True),
        rr(5, "a", "t2", True),
        rr(6, "a", "t3", False),
    ]
    s = summarize(rs)
    assert [x.model for x in s] == ["a", "b"]
    assert s[0].pass_rate == 0.6667


def test_render_markdown():
    md = render_markdown(summarize(RESULTS))
    lines = md.splitlines()
    assert lines[0] == "| Rank | Model | Passed | Pass rate | Tokens/s | Avg gen (s) | Max GPU MB |"
    assert lines[1] == "|---:|---|---:|---:|---:|---:|---:|"
    assert lines[2] == "| 1 | fast | 2/2 | 100.0% | 50.00 | 1.25 | - |"
    assert lines[3] == "| 2 | slow | 2/2 | 100.0% | 20.00 | 3.00 | 9000 |"
    assert lines[4] == "| 3 | zero | 0/1 | 0.0% | 0.00 | 0.50 | - |"
    assert len(lines) == 5
    assert md.endswith("\n")
    assert render_markdown([]) == "No results.\n"


def test_render_csv():
    out = render_csv(summarize(RESULTS)).splitlines()
    assert out[0] == (
        "model,tasks_total,tasks_passed,pass_rate,avg_tokens_per_second,"
        "avg_gen_seconds,total_completion_tokens,max_gpu_mem_mb"
    )
    assert out[1] == "fast,2,2,1.0,50.0,1.25,200,"
    assert out[2] == "slow,2,2,1.0,20.0,3.0,300,9000"
    assert len(out) == 4


def test_render_json():
    data = json.loads(render_json(summarize(RESULTS)))
    assert [d["model"] for d in data] == ["fast", "slow", "zero"]
    assert data[1]["max_gpu_mem_mb"] == 9000
    assert data[0]["max_gpu_mem_mb"] is None
    assert set(data[0]) == {
        "model",
        "tasks_total",
        "tasks_passed",
        "pass_rate",
        "avg_tokens_per_second",
        "avg_gen_seconds",
        "total_completion_tokens",
        "max_gpu_mem_mb",
    }
