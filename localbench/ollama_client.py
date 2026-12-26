"""Ollama HTTP client."""
from __future__ import annotations

import httpx
from dataclasses import dataclass

from localbench.config import DEFAULT_OLLAMA_URL
from localbench.errors import OllamaError


@dataclass(frozen=True)
class ModelInfo:
    name: str
    size_bytes: int
    parameter_size: str
    quantization: str
    family: str


@dataclass(frozen=True)
class GenerationResult:
    model: str
    text: str
    prompt_tokens: int
    completion_tokens: int
    total_duration_s: float
    load_duration_s: float
    prompt_eval_duration_s: float
    eval_duration_s: float

    @property
    def tokens_per_second(self) -> float:
        if self.eval_duration_s <= 0:
            return 0.0
        return self.completion_tokens / self.eval_duration_s


class OllamaClient:
    def __init__(self, base_url: str = DEFAULT_OLLAMA_URL, timeout_s: float = 600.0,
                 transport: httpx.BaseTransport | None = None) -> None:
        self._client = httpx.Client(base_url=base_url.rstrip("/"), timeout=timeout_s, transport=transport)

    def _request(self, method: str, path: str, json: dict | None = None) -> dict:
        try:
            response = self._client.request(method, path, json=json)
        except httpx.TimeoutException as exc:
            raise OllamaError(f"request to {path} timed out", None) from exc
        except httpx.HTTPError as exc:
            raise OllamaError(f"cannot reach Ollama: {exc}", None) from exc

        status = response.status_code
        if status >= 400:
            try:
                body = response.json()
                if isinstance(body, dict) and "error" in body:
                    message = body["error"]
                else:
                    message = response.text
            except Exception:
                message = response.text
            raise OllamaError(f"HTTP {status}: {message}", status_code=status) from None

        try:
            return response.json()
        except Exception:
            raise OllamaError("invalid JSON from Ollama", status_code=status) from None

    def version(self) -> str:
        data = self._request("GET", "/api/version")
        return data["version"]

    def list_models(self) -> list[ModelInfo]:
        data = self._request("GET", "/api/tags")
        models = data.get("models", [])
        result = []
        for item in models:
            details = item.get("details") or {}
            result.append(ModelInfo(
                name=item["name"],
                size_bytes=int(item.get("size", 0)),
                parameter_size=details.get("parameter_size", ""),
                quantization=details.get("quantization_level", ""),
                family=details.get("family", ""),
            ))
        return sorted(result, key=lambda x: x.name)

    def generate(self, model: str, prompt: str, *, system: str | None = None, num_ctx: int = 8192,
                 temperature: float = 0.2, think: bool = False, num_predict: int | None = None) -> GenerationResult:
        body = {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "think": think,
            "options": {"num_ctx": num_ctx, "temperature": temperature},
        }
        if system is not None:
            body["system"] = system
        if num_predict is not None:
            body["options"]["num_predict"] = num_predict

        data = self._request("POST", "/api/generate", json=body)
        return GenerationResult(
            model=data.get("model", model),
            text=data.get("response", ""),
            prompt_tokens=data.get("prompt_eval_count", 0),
            completion_tokens=data.get("eval_count", 0),
            total_duration_s=data.get("total_duration", 0) / 1e9,
            load_duration_s=data.get("load_duration", 0) / 1e9,
            prompt_eval_duration_s=data.get("prompt_eval_duration", 0) / 1e9,
            eval_duration_s=data.get("eval_duration", 0) / 1e9,
        )

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "OllamaClient":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
