import pytest

from localbench import __version__
from localbench.config import DEFAULT_OLLAMA_URL, Config, load_config
from localbench.errors import ConfigError, LocalBenchError, OllamaError, StorageError, TaskError


def test_version():
    assert __version__ == "0.1.0"


def test_error_hierarchy():
    e = OllamaError("boom", status_code=500)
    assert isinstance(e, LocalBenchError)
    assert e.status_code == 500
    assert str(e) == "boom"
    assert OllamaError("x").status_code is None
    for cls in (ConfigError, TaskError, StorageError, OllamaError):
        assert issubclass(cls, LocalBenchError)


def test_defaults_no_file_empty_env():
    c = load_config(None, env={})
    assert c == Config()
    assert c.ollama_url == DEFAULT_OLLAMA_URL == "http://127.0.0.1:11434"
    assert c.db_path == "localbench.db"
    assert c.request_timeout_s == 600.0
    assert c.sandbox_timeout_s == 20.0
    assert c.num_ctx == 8192
    assert c.temperature == 0.2
    assert c.think is False


def test_toml_file(tmp_path):
    p = tmp_path / "lb.toml"
    p.write_text(
        '[localbench]\nollama_url = "http://box:11434/"\nnum_ctx = 16384\ntemperature = 1\nthink = true\n',
        encoding="utf-8",
    )
    c = load_config(str(p), env={})
    assert c.ollama_url == "http://box:11434"
    assert c.num_ctx == 16384
    assert c.temperature == 1.0 and isinstance(c.temperature, float)
    assert c.think is True
    assert c.db_path == "localbench.db"


def test_file_without_table_uses_defaults(tmp_path):
    p = tmp_path / "lb.toml"
    p.write_text("", encoding="utf-8")
    assert load_config(str(p), env={}) == Config()


def test_missing_file(tmp_path):
    with pytest.raises(ConfigError):
        load_config(str(tmp_path / "nope.toml"), env={})


def test_invalid_toml(tmp_path):
    p = tmp_path / "bad.toml"
    p.write_text("[localbench\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(str(p), env={})


@pytest.mark.parametrize(
    "body",
    [
        "nope = 1",
        'num_ctx = "big"',
        "num_ctx = true",
        "num_ctx = 100",
        "think = 1",
        'temperature = "hot"',
        "temperature = 3.5",
        "request_timeout_s = 0",
        "sandbox_timeout_s = -1",
        "ollama_url = 5",
    ],
)
def test_invalid_values(tmp_path, body):
    p = tmp_path / "lb.toml"
    p.write_text("[localbench]\n" + body + "\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(str(p), env={})


def test_env_overrides():
    c = load_config(None, env={"OLLAMA_HOST": "192.0.2.10:11434", "LOCALBENCH_DB": "x.db"})
    assert c.ollama_url == "http://192.0.2.10:11434"
    assert c.db_path == "x.db"
    c2 = load_config(None, env={"OLLAMA_HOST": "https://ai.example.com/"})
    assert c2.ollama_url == "https://ai.example.com"


def test_env_beats_file(tmp_path):
    p = tmp_path / "lb.toml"
    p.write_text('[localbench]\nollama_url = "http://a:1"\n', encoding="utf-8")
    assert load_config(str(p), env={"OLLAMA_HOST": "http://b:2"}).ollama_url == "http://b:2"
    assert load_config(str(p), env={}).ollama_url == "http://a:1"


def test_env_none_uses_os_environ(monkeypatch):
    monkeypatch.setenv("LOCALBENCH_DB", "from-env.db")
    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    assert load_config().db_path == "from-env.db"


def test_frozen():
    with pytest.raises(Exception):
        Config().num_ctx = 1  # type: ignore[misc]
