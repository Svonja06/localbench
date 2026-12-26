"""localbench CLI entry point."""
from __future__ import annotations

import argparse
import dataclasses
import platform
import sys
from typing import Callable

from localbench.config import load_config
from localbench.ollama_client import OllamaClient
from localbench.report import render_csv, render_json, render_markdown, summarize
from localbench.runner import RunSettings, run_benchmark
from localbench.storage import Store
from localbench.tasks import filter_tasks, load_tasks
from localbench.errors import LocalBenchError


def main(
    argv: list[str] | None = None,
    *,
    client_factory: Callable | None = None,
    out: object = None,
    err: object = None,
) -> int:
    if argv is None:
        argv = sys.argv[1:]
    if out is None:
        out = sys.stdout
    if err is None:
        err = sys.stderr

    parser = argparse.ArgumentParser(prog="localbench")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--db", type=str, default=None)

    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("models")

    p_tasks = subparsers.add_parser("tasks")
    p_tasks.add_argument("--tasks-dir", type=str, default=None)

    p_run = subparsers.add_parser("run")
    p_run.add_argument("--model", action="append", default=[], required=True)
    p_run.add_argument("--task", action="append", default=None)
    p_run.add_argument("--difficulty", type=str, default=None)
    p_run.add_argument("--tag", action="append", default=None)
    p_run.add_argument("--attempts", type=int, default=1)
    p_run.add_argument("--tasks-dir", type=str, default=None)
    p_run.add_argument("--think", action="store_true")
    p_run.add_argument("--num-ctx", type=int, default=None)
    p_run.add_argument("--temperature", type=float, default=None)
    p_run.add_argument("--num-predict", type=int, default=None)
    p_run.add_argument("--notes", type=str, default="")

    p_report = subparsers.add_parser("report")
    p_report.add_argument("run_id", type=int, nargs="?", default=None)
    p_report.add_argument("--format", type=str, default="markdown", choices=["markdown", "csv", "json"])

    p_history = subparsers.add_parser("history")
    p_history.add_argument("--limit", type=int, default=10)

    p_serve = subparsers.add_parser("serve")
    p_serve.add_argument("--host", type=str, default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8765)

    args = parser.parse_args(argv)

    try:
        cfg = load_config(args.config)
        if args.db:
            cfg = dataclasses.replace(cfg, db_path=args.db)

        if args.command == "models":
            return _cmd_models(cfg, client_factory, out)
        elif args.command == "tasks":
            return _cmd_tasks(cfg, args, out)
        elif args.command == "run":
            return _cmd_run(cfg, args, client_factory, out)
        elif args.command == "report":
            return _cmd_report(cfg, args, out, err)
        elif args.command == "history":
            return _cmd_history(cfg, args, out)
        elif args.command == "serve":
            return _cmd_serve(cfg, args, out)
    except LocalBenchError as e:
        print(f"error: {e}", file=err)
        return 2


def _cmd_models(cfg, client_factory, out):
    factory = client_factory or (lambda c: OllamaClient(c.ollama_url, c.request_timeout_s))
    client = factory(cfg)
    try:
        for m in client.list_models():
            print(f"{m.name}\t{m.parameter_size}\t{m.quantization}\t{m.size_bytes / 1e9:.1f} GB", file=out)
    finally:
        if hasattr(client, "close"):
            client.close()
    return 0


def _cmd_tasks(cfg, args, out):
    tasks = load_tasks(args.tasks_dir)
    for t in tasks:
        print(f"{t.id}\t{t.difficulty}\t{t.title}", file=out)
    return 0


def _cmd_run(cfg, args, client_factory, out):
    factory = client_factory or (lambda c: OllamaClient(c.ollama_url, c.request_timeout_s))
    client = factory(cfg)
    try:
        tasks = load_tasks(args.tasks_dir)
        tasks = filter_tasks(tasks, ids=args.task, difficulty=args.difficulty, tags=args.tag)
        settings = RunSettings(
            num_ctx=args.num_ctx or cfg.num_ctx,
            temperature=cfg.temperature if args.temperature is None else args.temperature,
            think=args.think or cfg.think,
            attempts=args.attempts,
            sandbox_timeout_s=cfg.sandbox_timeout_s,
            num_predict=args.num_predict,
        )

        with Store(cfg.db_path) as store:
            def progress(kind, data):
                if kind == "result":
                    model = data["model"]
                    task_id = data["task_id"]
                    attempt = data["attempt"]
                    passed = data["passed"]
                    error = data.get("error", "")
                    status = "PASS" if passed else "FAIL"
                    if error:
                        print(f"[{model}] {task_id} attempt {attempt}: {status} ({error})", file=out)
                    else:
                        print(f"[{model}] {task_id} attempt {attempt}: {status}", file=out)

            run_id = run_benchmark(
                client,
                store,
                args.model,
                tasks,
                settings=settings,
                progress=progress,
                host=platform.node(),
                notes=args.notes,
            )
            print(f"run {run_id} finished", file=out)
            print(render_markdown(summarize(store.get_results(run_id))), end="", file=out)
        return 0
    finally:
        if hasattr(client, "close"):
            client.close()


def _cmd_report(cfg, args, out, err):
    with Store(cfg.db_path) as store:
        if args.run_id is not None:
            run = store.get_run(args.run_id)
            if run is None:
                print(f"run {args.run_id} not found", file=err)
                return 1
            run_id = args.run_id
        else:
            runs = store.list_runs(limit=1)
            if not runs:
                print("no runs found", file=err)
                return 1
            run_id = runs[0].id

        results = store.get_results(run_id)
        summaries = summarize(results)
        fmt = args.format
        if fmt == "markdown":
            print(render_markdown(summaries), end="", file=out)
        elif fmt == "csv":
            print(render_csv(summaries), end="", file=out)
        elif fmt == "json":
            print(render_json(summaries), file=out)
        return 0


def _cmd_history(cfg, args, out):
    with Store(cfg.db_path) as store:
        runs = store.list_runs(limit=args.limit)
        if not runs:
            print("no runs yet", file=out)
        else:
            for r in runs:
                print(f"{r.id}\t{r.status}\t{r.started_at}\t{','.join(r.models)}\t{len(r.task_ids)} tasks", file=out)
        return 0


def _cmd_serve(cfg, args, out):
    from localbench.web import serve
    print(f"serving on http://{args.host}:{args.port}", file=out)
    serve(cfg.db_path, args.host, args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
