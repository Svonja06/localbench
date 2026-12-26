"""localbench report aggregation."""
from __future__ import annotations

import csv
import dataclasses
import io
import json
from collections import defaultdict

from localbench.storage import ResultRecord


@dataclasses.dataclass(frozen=True)
class ModelSummary:
    model: str
    tasks_total: int
    tasks_passed: int
    pass_rate: float
    avg_tokens_per_second: float
    avg_gen_seconds: float
    total_completion_tokens: int
    max_gpu_mem_mb: int | None


CSV_FIELDS = [
    "model",
    "tasks_total",
    "tasks_passed",
    "pass_rate",
    "avg_tokens_per_second",
    "avg_gen_seconds",
    "total_completion_tokens",
    "max_gpu_mem_mb",
]


def summarize(results: list[ResultRecord]) -> list[ModelSummary]:
    if not results:
        return []

    models: dict[str, list[ResultRecord]] = defaultdict(list)
    for r in results:
        models[r.model].append(r)

    summaries: list[ModelSummary] = []
    for model, recs in models.items():
        tasks_total = len(set(r.task_id for r in recs))
        tasks_passed = len(set(r.task_id for r in recs if r.passed))
        pass_rate = round(tasks_passed / tasks_total, 4) if tasks_total > 0 else 0.0

        tps_vals = [r.tokens_per_second for r in recs if r.completion_tokens > 0]
        avg_tps = round(sum(tps_vals) / len(tps_vals), 2) if tps_vals else 0.0

        avg_gen = round(sum(r.gen_seconds for r in recs) / len(recs), 2)

        total_ct = sum(r.completion_tokens for r in recs)

        gpu_vals = [r.gpu_mem_mb for r in recs if r.gpu_mem_mb is not None]
        max_gpu = max(gpu_vals) if gpu_vals else None

        summaries.append(
            ModelSummary(
                model=model,
                tasks_total=tasks_total,
                tasks_passed=tasks_passed,
                pass_rate=pass_rate,
                avg_tokens_per_second=avg_tps,
                avg_gen_seconds=avg_gen,
                total_completion_tokens=total_ct,
                max_gpu_mem_mb=max_gpu,
            )
        )

    summaries.sort(key=lambda s: (-s.pass_rate, -s.avg_tokens_per_second, s.model))
    return summaries


def render_markdown(summaries: list[ModelSummary]) -> str:
    if not summaries:
        return "No results.\n"

    lines = [
        "| Rank | Model | Passed | Pass rate | Tokens/s | Avg gen (s) | Max GPU MB |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ]
    for rank, s in enumerate(summaries, start=1):
        gpu = str(s.max_gpu_mem_mb) if s.max_gpu_mem_mb is not None else "-"
        lines.append(
            f"| {rank} | {s.model} | {s.tasks_passed}/{s.tasks_total} | {s.pass_rate * 100:.1f}% | {s.avg_tokens_per_second:.2f} | {s.avg_gen_seconds:.2f} | {gpu} |"
        )
    return "\n".join(lines) + "\n"


def render_csv(summaries: list[ModelSummary]) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(CSV_FIELDS)
    for s in summaries:
        row = [
            s.model,
            s.tasks_total,
            s.tasks_passed,
            s.pass_rate,
            s.avg_tokens_per_second,
            s.avg_gen_seconds,
            s.total_completion_tokens,
            s.max_gpu_mem_mb,
        ]
        row = ["" if v is None else v for v in row]
        writer.writerow(row)
    return buf.getvalue()


def render_json(summaries: list[ModelSummary]) -> str:
    return json.dumps([dataclasses.asdict(s) for s in summaries], indent=2)
