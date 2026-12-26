import json

import pytest

from localbench.errors import TaskError
from localbench.tasks import Task, build_prompt, extract_code, filter_tasks, load_tasks, task_from_dict


def td(**kw):
    d = {
        "id": "add-two",
        "title": "Add two numbers",
        "difficulty": "easy",
        "prompt": "Implement add(a, b).",
        "entry_point": "add",
        "test_code": "from solution import add\n\ndef test_add():\n    assert add(1, 2) == 3\n",
        "reference_solution": "def add(a, b):\n    return a + b\n",
        "tags": ["math"],
    }
    d.update(kw)
    return d


def test_task_from_dict():
    t = task_from_dict(td())
    assert isinstance(t, Task)
    assert t.id == "add-two"
    assert t.tags == ("math",)
    assert t.entry_point == "add"
    no_tags = {k: v for k, v in td().items() if k != "tags"}
    assert task_from_dict(no_tags).tags == ()


@pytest.mark.parametrize(
    "bad",
    [
        {"id": ""},
        {"id": "Bad Id"},
        {"difficulty": "extreme"},
        {"entry_point": ""},
        {"tags": "math"},
        {"tags": [1]},
        {"prompt": 5},
    ],
)
def test_task_from_dict_invalid(bad):
    with pytest.raises(TaskError):
        task_from_dict(td(**bad))


@pytest.mark.parametrize(
    "missing", ["id", "title", "difficulty", "prompt", "entry_point", "test_code", "reference_solution"]
)
def test_task_from_dict_missing(missing):
    d = td()
    del d[missing]
    with pytest.raises(TaskError):
        task_from_dict(d)


def write(directory, name, obj):
    text = obj if isinstance(obj, str) else json.dumps(obj)
    (directory / name).write_text(text, encoding="utf-8")


def test_load_tasks_sorted(tmp_path):
    write(tmp_path, "b.json", td(id="zeta"))
    write(tmp_path, "a.json", td(id="alpha"))
    (tmp_path / "notes.txt").write_text("ignore me", encoding="utf-8")
    assert [t.id for t in load_tasks(tmp_path)] == ["alpha", "zeta"]
    assert [t.id for t in load_tasks(str(tmp_path))] == ["alpha", "zeta"]


def test_load_tasks_duplicate(tmp_path):
    write(tmp_path, "a.json", td(id="same"))
    write(tmp_path, "b.json", td(id="same"))
    with pytest.raises(TaskError):
        load_tasks(tmp_path)


def test_load_tasks_bad_json(tmp_path):
    write(tmp_path, "broken.json", "{nope")
    with pytest.raises(TaskError) as ei:
        load_tasks(tmp_path)
    assert "broken.json" in str(ei.value)


def test_load_tasks_invalid_task_names_file(tmp_path):
    write(tmp_path, "x.json", td(difficulty="nah"))
    with pytest.raises(TaskError) as ei:
        load_tasks(tmp_path)
    assert "x.json" in str(ei.value)


def test_load_tasks_missing_dir(tmp_path):
    with pytest.raises(TaskError):
        load_tasks(tmp_path / "missing")


def test_filter_tasks():
    ts = [
        task_from_dict(td(id="a", difficulty="easy", tags=["x"])),
        task_from_dict(td(id="b", difficulty="hard", tags=["y"])),
        task_from_dict(td(id="c", difficulty="easy", tags=["y", "x"])),
    ]
    assert filter_tasks(ts) == ts
    assert [t.id for t in filter_tasks(ts, ids=["c", "a"])] == ["a", "c"]
    assert [t.id for t in filter_tasks(ts, difficulty="easy")] == ["a", "c"]
    assert [t.id for t in filter_tasks(ts, tags=["y"])] == ["b", "c"]
    assert [t.id for t in filter_tasks(ts, difficulty="easy", tags=["y"])] == ["c"]
    with pytest.raises(TaskError):
        filter_tasks(ts, ids=["zzz"])


def test_build_prompt():
    t = task_from_dict(td())
    assert build_prompt(t) == (
        "You are solving a Python coding task.\n"
        "Write a complete Python module that defines the function `add`.\n"
        "Return ONLY one Python code block, with no explanation.\n"
        "\n"
        "Task:\n"
        "Implement add(a, b).\n"
    )


def test_extract_code_variants():
    assert extract_code("```python\ndef f():\n    return 1\n```") == "def f():\n    return 1\n"
    assert extract_code("Here:\n```py\nx = 1\n```\nbye") == "x = 1\n"
    assert extract_code("```\ny = 2\n```") == "y = 2\n"
    assert extract_code("def g():\n    pass\n\n") == "def g():\n    pass\n"
    assert extract_code("<think>\n```python\nwrong = 1\n```\n</think>\n```python\nright = 1\n```") == "right = 1\n"
    assert extract_code("```text\nnot code\n```\n```python\na = 1\n```") == "a = 1\n"
    assert extract_code("```python\na = 1\n```\n```python\nlonger = [1, 2, 3]\n```") == "longer = [1, 2, 3]\n"
    assert extract_code("   ") == ""
    assert extract_code("<think>only thinking</think>") == ""
    assert extract_code("```python\nunterminated = True\n") == "unterminated = True\n"
