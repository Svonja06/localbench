"""Benchmark orchestration."""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Callable

from localbench.errors import OllamaError
from localbench.gpu import query_gpus
from localbench.sandbox import run_candidate
from localbench.storage import Store
from localbench.tasks import Task, build_prompt, extract_code

ProgressCallback = Callable[[str, dict], None]


@dataclass(frozen=True)
class RunSettings:
    num_ctx: int = 8192
    temperature: float = 0.2
    think: bool = False
    attempts: int = 1
    sandbox_timeout_s: float = 20.0
    num_predict: int | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def run_benchmark(
    client,
    store: Store,
    models: list[str],
    tasks: list[Task],
    settings: RunSettings = RunSettings(),
    *,
    sandbox=run_candidate,
    gpu_probe=query_gpus,
    progress: ProgressCallback | None = None,
    host: str = "",
    notes: str = "",
) -> int:
    if not models or not tasks:
        raise ValueError("models and tasks must not be empty")

    run_id = store.create_run(models, [t.id for t in tasks], settings.to_dict(), host=host, notes=notes)

    def emit(kind: str, data: dict) -> None:
        if progress is not None:
            progress(kind, data)

    emit("run_started", {"run_id": run_id, "models": list(models), "tasks": [t.id for t in tasks]})

    try:
        for model in models:
            for task in tasks:
                for attempt in range(1, settings.attempts + 1):
                    try:
                        res = client.generate(
                            model,
                            build_prompt(task),
                            num_ctx=settings.num_ctx,
                            temperature=settings.temperature,
                            think=settings.think,
                            num_predict=settings.num_predict,
                        )
                    except OllamaError as e:
                        store.add_result(
                            run_id,
                            model=model,
                            task_id=task.id,
                            attempt=attempt,
                            passed=False,
                            error=str(e),
                            gen_seconds=0.0,
                        )
                        emit("result", {"run_id": run_id, "model": model, "task_id": task.id, "attempt": attempt, "passed": False, "error": str(e)})
                        continue

                    code = extract_code(res.text)
                    if code == "":
                        store.add_result(
                            run_id,
                            model=model,
                            task_id=task.id,
                            attempt=attempt,
                            passed=False,
                            error="no code in response",
                            completion_tokens=res.completion_tokens,
                            prompt_tokens=res.prompt_tokens,
                            tokens_per_second=res.tokens_per_second,
                            gen_seconds=res.total_duration_s,
                            test_seconds=0.0,
                        )
                        emit("result", {"run_id": run_id, "model": model, "task_id": task.id, "attempt": attempt, "passed": False, "error": "no code in response"})
                        continue

                    sr = sandbox(code, task.test_code, settings.sandbox_timeout_s)
                    samples = gpu_probe()
                    gpu_mem = max(s.memory_used_mb for s in samples) if samples else None
                    error = "" if sr.passed else ("timeout" if sr.timed_out else "tests failed")

                    store.add_result(
                        run_id,
                        model=model,
                        task_id=task.id,
                        attempt=attempt,
                        passed=sr.passed,
                        timed_out=sr.timed_out,
                        error=error,
                        completion_tokens=res.completion_tokens,
                        prompt_tokens=res.prompt_tokens,
                        tokens_per_second=res.tokens_per_second,
                        gen_seconds=res.total_duration_s,
                        test_seconds=sr.duration_s,
                        gpu_mem_mb=gpu_mem,
                        code=code,
                        output=sr.output,
                    )
                    emit("result", {"run_id": run_id, "model": model, "task_id": task.id, "attempt": attempt, "passed": sr.passed, "error": error})

                    if sr.passed:
                        break
    except Exception:
        store.finish_run(run_id, "failed")
        emit("run_finished", {"run_id": run_id, "status": "failed"})
        raise

    store.finish_run(run_id, "finished")
    emit("run_finished", {"run_id": run_id, "status": "finished"})
    return run_id
