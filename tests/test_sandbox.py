from localbench.sandbox import SandboxResult, run_candidate

GOOD = "def add(a, b):\n    return a + b\n"
TESTS = "from solution import add\n\n\ndef test_add():\n    assert add(2, 3) == 5\n"


def test_pass():
    r = run_candidate(GOOD, TESTS, timeout_s=60)
    assert isinstance(r, SandboxResult)
    assert r.passed is True
    assert r.exit_code == 0
    assert r.timed_out is False
    assert r.duration_s > 0
    assert isinstance(r.output, str)


def test_fail():
    r = run_candidate("def add(a, b):\n    return a - b\n", TESTS, timeout_s=60)
    assert r.passed is False
    assert r.exit_code == 1
    assert "assert" in r.output


def test_syntax_error():
    r = run_candidate("def add(:\n", TESTS, timeout_s=60)
    assert r.passed is False
    assert r.exit_code not in (0, None)


def test_timeout():
    slow = "import time\n\n\ndef add(a, b):\n    time.sleep(30)\n    return a + b\n"
    r = run_candidate(slow, TESTS, timeout_s=3)
    assert r.timed_out is True
    assert r.passed is False
    assert r.exit_code is None
    assert r.duration_s < 20


def test_output_truncated():
    noisy = "from solution import add\n\n\ndef test_add():\n    assert False, 'y' * 20000\n"
    r = run_candidate(GOOD, noisy, timeout_s=60)
    assert r.passed is False
    assert 0 < len(r.output) <= 4000


def test_isolated_tempdir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    run_candidate(GOOD, TESTS, timeout_s=60)
    assert not (tmp_path / "solution.py").exists()
    assert not (tmp_path / "test_solution.py").exists()
