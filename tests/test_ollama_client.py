import json

import httpx
import pytest

from localbench.errors import OllamaError
from localbench.ollama_client import GenerationResult, ModelInfo, OllamaClient


def make(handler):
    return OllamaClient("http://ollama.test:11434/", timeout_s=5, transport=httpx.MockTransport(handler))


TAGS = {
    "models": [
        {
            "name": "qwen3:8b",
            "size": 5200000000,
            "details": {"parameter_size": "8.2B", "quantization_level": "Q4_K_M", "family": "qwen3"},
        },
        {"name": "a-model:latest", "size": 100},
    ]
}


def test_version():
    def h(req):
        assert req.method == "GET"
        assert req.url.path == "/api/version"
        assert req.url.host == "ollama.test"
        return httpx.Response(200, json={"version": "0.40.21"})

    assert make(h).version() == "0.40.21"


def test_list_models_sorted_and_defaults():
    def h(req):
        assert req.url.path == "/api/tags"
        return httpx.Response(200, json=TAGS)

    ms = make(h).list_models()
    assert [m.name for m in ms] == ["a-model:latest", "qwen3:8b"]
    assert ms[0] == ModelInfo(name="a-model:latest", size_bytes=100, parameter_size="", quantization="", family="")
    assert ms[1] == ModelInfo(
        name="qwen3:8b", size_bytes=5200000000, parameter_size="8.2B", quantization="Q4_K_M", family="qwen3"
    )


def test_generate_payload_and_result():
    seen = {}

    def h(req):
        seen["method"] = req.method
        seen["path"] = req.url.path
        seen["body"] = json.loads(req.content)
        return httpx.Response(
            200,
            json={
                "model": "qwen3:8b",
                "response": "hello",
                "prompt_eval_count": 10,
                "eval_count": 50,
                "total_duration": 3_000_000_000,
                "load_duration": 500_000_000,
                "prompt_eval_duration": 250_000_000,
                "eval_duration": 2_000_000_000,
            },
        )

    r = make(h).generate("qwen3:8b", "Say hi")
    assert seen["method"] == "POST"
    assert seen["path"] == "/api/generate"
    assert seen["body"] == {
        "model": "qwen3:8b",
        "prompt": "Say hi",
        "stream": False,
        "think": False,
        "options": {"num_ctx": 8192, "temperature": 0.2},
    }
    assert r == GenerationResult(
        model="qwen3:8b",
        text="hello",
        prompt_tokens=10,
        completion_tokens=50,
        total_duration_s=3.0,
        load_duration_s=0.5,
        prompt_eval_duration_s=0.25,
        eval_duration_s=2.0,
    )
    assert r.tokens_per_second == 25.0


def test_generate_optional_fields_and_missing_stats():
    seen = {}

    def h(req):
        seen["body"] = json.loads(req.content)
        return httpx.Response(200, json={"response": "x"})

    r = make(h).generate("m", "p", system="sys", num_ctx=4096, temperature=0.0, think=True, num_predict=256)
    assert seen["body"] == {
        "model": "m",
        "prompt": "p",
        "stream": False,
        "think": True,
        "system": "sys",
        "options": {"num_ctx": 4096, "temperature": 0.0, "num_predict": 256},
    }
    assert r.model == "m"
    assert r.text == "x"
    assert r.completion_tokens == 0
    assert r.eval_duration_s == 0.0
    assert r.tokens_per_second == 0.0


def test_http_error_with_json_message():
    c = make(lambda r: httpx.Response(404, json={"error": "model 'x' not found"}))
    with pytest.raises(OllamaError) as ei:
        c.generate("x", "p")
    assert ei.value.status_code == 404
    assert "404" in str(ei.value)
    assert "model 'x' not found" in str(ei.value)


def test_http_error_plain_text():
    c = make(lambda r: httpx.Response(500, text="internal oops"))
    with pytest.raises(OllamaError) as ei:
        c.list_models()
    assert ei.value.status_code == 500
    assert "internal oops" in str(ei.value)


def test_connect_error():
    def h(req):
        raise httpx.ConnectError("refused", request=req)

    with pytest.raises(OllamaError) as ei:
        make(h).version()
    assert ei.value.status_code is None


def test_timeout():
    def h(req):
        raise httpx.ReadTimeout("slow", request=req)

    with pytest.raises(OllamaError) as ei:
        make(h).generate("m", "p")
    assert "timed out" in str(ei.value).lower()


def test_invalid_json():
    with pytest.raises(OllamaError):
        make(lambda r: httpx.Response(200, text="not json")).version()


def test_context_manager():
    with make(lambda r: httpx.Response(200, json={"version": "1"})) as c:
        assert c.version() == "1"
