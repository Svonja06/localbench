import pytest

from localbench.errors import StorageError
from localbench.storage import ResultRecord, RunRecord, Store


@pytest.fixture
def store():
    s = Store(":memory:")
    yield s
    s.close()


def test_schema_version(store):
    assert store.schema_version() == 1


def test_create_and_get_run(store):
    rid = store.create_run(["m1", "m2"], ["t1"], {"num_ctx": 8192}, host="bench-host", notes="first")
    r = store.get_run(rid)
    assert isinstance(r, RunRecord)
    assert r.id == rid
    assert r.status == "running"
    assert r.finished_at is None
    assert r.models == ["m1", "m2"]
    assert r.task_ids == ["t1"]
    assert r.settings == {"num_ctx": 8192}
    assert r.host == "bench-host"
    assert r.notes == "first"
    assert "T" in r.started_at and r.started_at.endswith("+00:00")


def test_get_missing_run(store):
    assert store.get_run(999) is None


def test_finish_run(store):
    rid = store.create_run(["m"], ["t"], {})
    store.finish_run(rid)
    r = store.get_run(rid)
    assert r.status == "finished"
    assert r.finished_at is not None and r.finished_at.endswith("+00:00")
    rid2 = store.create_run(["m"], ["t"], {})
    store.finish_run(rid2, status="failed")
    assert store.get_run(rid2).status == "failed"


def test_finish_run_errors(store):
    with pytest.raises(StorageError):
        store.finish_run(999)
    rid = store.create_run(["m"], ["t"], {})
    with pytest.raises(StorageError):
        store.finish_run(rid, status="running")


def test_add_and_get_results(store):
    rid = store.create_run(["m1", "m2"], ["t1"], {})
    a = store.add_result(
        rid,
        model="m1",
        task_id="t1",
        passed=True,
        completion_tokens=100,
        prompt_tokens=7,
        tokens_per_second=42.5,
        gen_seconds=2.0,
        test_seconds=0.5,
        gpu_mem_mb=9000,
        code="x=1",
        output="ok",
    )
    b = store.add_result(rid, model="m2", task_id="t1", passed=False, attempt=2, timed_out=True, error="timeout")
    res = store.get_results(rid)
    assert [x.id for x in res] == [a, b]
    r0, r1 = res
    assert isinstance(r0, ResultRecord)
    assert r0.run_id == rid and r0.model == "m1" and r0.task_id == "t1"
    assert r0.passed is True and r0.timed_out is False
    assert r0.attempt == 1
    assert r0.completion_tokens == 100 and r0.prompt_tokens == 7
    assert r0.tokens_per_second == 42.5 and r0.gen_seconds == 2.0 and r0.test_seconds == 0.5
    assert r0.gpu_mem_mb == 9000
    assert r0.code == "x=1" and r0.output == "ok" and r0.error == ""
    assert r0.created_at.endswith("+00:00")
    assert r1.passed is False and r1.timed_out is True
    assert r1.error == "timeout" and r1.attempt == 2
    assert r1.gpu_mem_mb is None and r1.completion_tokens == 0
    assert [x.model for x in store.get_results(rid, model="m2")] == ["m2"]


def test_add_result_unknown_run(store):
    with pytest.raises(StorageError):
        store.add_result(999, model="m", task_id="t", passed=True)


def test_list_runs_newest_first_and_limit(store):
    ids = [store.create_run(["m"], ["t"], {}) for _ in range(3)]
    assert [r.id for r in store.list_runs()] == ids[::-1]
    assert [r.id for r in store.list_runs(limit=2)] == ids[::-1][:2]


def test_delete_run_cascades(store):
    rid = store.create_run(["m"], ["t"], {})
    store.add_result(rid, model="m", task_id="t", passed=True)
    assert store.delete_run(rid) is True
    assert store.get_run(rid) is None
    assert store.get_results(rid) == []
    assert store.delete_run(rid) is False


def test_file_db_persists(tmp_path):
    p = tmp_path / "sub" / "lb.db"
    with Store(str(p)) as s:
        rid = s.create_run(["m"], ["t"], {"a": 1})
    assert p.exists()
    with Store(str(p)) as s:
        assert s.get_run(rid).models == ["m"]
        assert s.get_run(rid).settings == {"a": 1}
