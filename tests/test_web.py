import json
import threading
import urllib.error
import urllib.request

import pytest

from localbench import __version__
from localbench.storage import Store
from localbench.web import create_server


@pytest.fixture
def server(tmp_path):
    db = str(tmp_path / "w.db")
    with Store(db) as s:
        rid = s.create_run(["m1"], ["t1"], {"attempts": 1}, host="bench-host")
        s.add_result(
            rid,
            model="m1",
            task_id="t1",
            passed=True,
            completion_tokens=10,
            tokens_per_second=20.0,
            code="SECRET_CODE",
            output="SECRET_OUT",
        )
        s.finish_run(rid)
    srv = create_server(db, "127.0.0.1", 0)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()
    srv.server_close()


def get(url):
    try:
        with urllib.request.urlopen(url, timeout=10) as r:
            return r.status, r.headers.get("Content-Type", ""), r.read().decode("utf-8")
    except urllib.error.HTTPError as e:
        return e.code, e.headers.get("Content-Type", ""), e.read().decode("utf-8")


def test_index(server):
    status, ctype, body = get(server + "/")
    assert status == 200
    assert "text/html" in ctype
    assert "<title>localbench</title>" in body
    assert "/api/runs" in body


def test_health(server):
    status, ctype, body = get(server + "/api/health")
    assert status == 200
    assert "application/json" in ctype
    assert json.loads(body) == {"status": "ok", "version": __version__}


def test_runs(server):
    status, _, body = get(server + "/api/runs")
    assert status == 200
    data = json.loads(body)
    assert len(data) == 1
    assert data[0]["id"] == 1
    assert data[0]["models"] == ["m1"]
    assert data[0]["status"] == "finished"
    assert data[0]["host"] == "bench-host"


def test_runs_limit(server):
    status, _, body = get(server + "/api/runs?limit=5")
    assert status == 200 and len(json.loads(body)) == 1
    for bad in ("abc", "0", "1001"):
        status, _, body = get(server + "/api/runs?limit=" + bad)
        assert status == 400
        assert json.loads(body) == {"error": "invalid limit"}


def test_run_detail(server):
    status, _, body = get(server + "/api/runs/1")
    assert status == 200
    d = json.loads(body)
    assert d["run"]["id"] == 1
    assert d["summary"][0]["model"] == "m1"
    assert d["summary"][0]["tasks_passed"] == 1
    r = d["results"][0]
    assert r["task_id"] == "t1"
    assert r["passed"] is True
    assert "code" not in r and "output" not in r
    assert "SECRET" not in body


def test_run_missing(server):
    status, _, body = get(server + "/api/runs/999")
    assert status == 404
    assert json.loads(body) == {"error": "run not found"}
    status, _, body = get(server + "/api/runs/abc")
    assert status == 404
    assert json.loads(body) == {"error": "not found"}


def test_unknown_path(server):
    status, ctype, body = get(server + "/nope")
    assert status == 404
    assert "application/json" in ctype
    assert json.loads(body) == {"error": "not found"}
