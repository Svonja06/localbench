"""localbench tasks: model, loader, prompt builder, and code extractor."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from localbench.errors import TaskError

DIFFICULTIES = ("easy", "medium", "hard")
TASK_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*$")
BUNDLED_TASKS_DIR = Path(__file__).parent / "data" / "tasks"


@dataclass(frozen=True)
class Task:
    id: str
    title: str
    difficulty: str
    prompt: str
    entry_point: str
    test_code: str
    reference_solution: str
    tags: tuple[str, ...] = ()


def task_from_dict(d: dict) -> Task:
    required = ("id", "title", "difficulty", "prompt", "entry_point", "test_code", "reference_solution")
    for key in required:
        if key not in d or not isinstance(d[key], str) or not d[key]:
            raise TaskError(f"missing or invalid field: {key}")
    if not TASK_ID_RE.match(d["id"]):
        raise TaskError(f"invalid task id: {d['id']}")
    if d["difficulty"] not in DIFFICULTIES:
        raise TaskError(f"invalid difficulty: {d['difficulty']}")

    tags = d.get("tags")
    if tags is not None:
        if not isinstance(tags, list) or not all(isinstance(t, str) for t in tags):
            raise TaskError("tags must be a list of strings")
        tags = tuple(tags)
    else:
        tags = ()

    return Task(
        id=d["id"],
        title=d["title"],
        difficulty=d["difficulty"],
        prompt=d["prompt"],
        entry_point=d["entry_point"],
        test_code=d["test_code"],
        reference_solution=d["reference_solution"],
        tags=tags,
    )


def load_tasks(directory: str | Path | None = None) -> list[Task]:
    if directory is None:
        directory = BUNDLED_TASKS_DIR
    path = Path(directory)
    if not path.exists() or not path.is_dir():
        raise TaskError(f"directory not found: {path}")

    tasks: list[Task] = []
    seen_ids: set[str] = set()
    for json_file in sorted(path.glob("*.json")):
        try:
            text = json_file.read_text(encoding="utf-8")
            d = json.loads(text)
            task = task_from_dict(d)
        except TaskError as e:
            raise TaskError(f"{json_file.name}: {e}") from e
        except json.JSONDecodeError as e:
            raise TaskError(f"{json_file.name}: {e}") from e

        if task.id in seen_ids:
            raise TaskError(f"duplicate task id: {task.id}")
        seen_ids.add(task.id)
        tasks.append(task)

    return sorted(tasks, key=lambda t: t.id)


def filter_tasks(tasks: list[Task], ids: list[str] | None = None, difficulty: str | None = None,
                 tags: list[str] | None = None) -> list[Task]:
    result = list(tasks)
    if ids is not None:
        ids_set = set(ids)
        task_ids = {t.id for t in tasks}
        for req_id in ids:
            if req_id not in task_ids:
                raise TaskError(f"unknown task id: {req_id}")
        result = [t for t in result if t.id in ids_set]

    if difficulty is not None:
        result = [t for t in result if t.difficulty == difficulty]

    if tags is not None:
        tags_set = set(tags)
        result = [t for t in result if tags_set.intersection(t.tags)]

    return result


def build_prompt(task: Task) -> str:
    return (
        "You are solving a Python coding task.\n"
        f"Write a complete Python module that defines the function `{task.entry_point}`.\n"
        "Return ONLY one Python code block, with no explanation.\n"
        "\n"
        "Task:\n"
        f"{task.prompt}\n"
    )


def extract_code(text: str) -> str:
    _OPEN = "<" + "think>"
    _CLOSE = "<" + "/think>"
    text = re.sub(re.escape(_OPEN) + ".*?" + re.escape(_CLOSE), "", text, flags=re.DOTALL)

    fence_pattern = re.compile(r"```([A-Za-z0-9_+-]*)[ \t]*\n(.*?)```", re.DOTALL)
    matches = list(fence_pattern.finditer(text))

    if matches:
        candidates = [m for m in matches if m.group(1).lower() in ("python", "py")]
        if not candidates:
            candidates = [m for m in matches if m.group(1) == ""]
        if not candidates:
            candidates = matches
        best = max(candidates, key=lambda m: len(m.group(2)))
        s = best.group(2)
    elif "```" in text:
        idx = text.find("```")
        rest = text[idx + 3:]
        nl = rest.find("\n")
        if nl != -1:
            s = rest[nl + 1:]
        else:
            s = rest
    else:
        s = text

    s = s.strip()
    return s if s == "" else s + "\n"
