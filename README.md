# localbench

[![CI](https://github.com/Svonja06/localbench/actions/workflows/ci.yml/badge.svg)](https://github.com/Svonja06/localbench/actions/workflows/ci.yml)

`localbench` is a lightweight, offline-first benchmarking framework for evaluating local LLMs on Python coding tasks. It executes generated solutions in a sandboxed environment, tracks results in a local SQLite database, and generates leaderboards.

## Features

- Run Python coding benchmarks locally with Ollama
- Sandboxed execution with `pytest`
- SQLite persistence and run history
- Markdown, CSV, and JSON report exports
- Built-in web dashboard
- No external cloud dependencies

## Quick start

```bash
pip install -e ".[dev]"
localbench models
localbench run --model qwen3:8b --difficulty easy
localbench report
localbench serve
```

## Configuration

Create a `localbench.toml` file:

```toml
[localbench]
ollama_url = "http://127.0.0.1:11434"
db_path = "localbench.db"
num_ctx = 8192
temperature = 0.2
think = false
```

Environment variables override configuration file settings:

- `OLLAMA_HOST`: sets `ollama_url`
- `LOCALBENCH_DB`: sets `db_path`

## Writing your own tasks

Place `.json` files in `localbench/data/tasks/`. Each file must contain:

- `id`: unique slug
- `title`: display name
- `difficulty`: `easy`, `medium`, or `hard`
- `prompt`: task description
- `entry_point`: function name to implement
- `test_code`: `pytest` code importing `solution`
- `reference_solution`: correct implementation
- `tags`: list of strings

## Development

```bash
python -m pytest
```

## License

This project is released under the MIT License (see [LICENSE](LICENSE)).
