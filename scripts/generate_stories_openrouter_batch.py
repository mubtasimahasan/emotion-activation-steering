"""Submit, inspect, and collect story-generation batches through OpenRouter.

The default submission contains 2,000 topic requests for one language. Each
request asks for three stories. Batches run asynchronously and may take up to
24 hours; use ``status`` to poll and ``collect`` after completion.

    export OPENROUTER_API_KEY=...
    python scripts/generate_stories_openrouter_batch.py submit --language en
    python scripts/generate_stories_openrouter_batch.py status --batch-id batch_...
    python scripts/generate_stories_openrouter_batch.py collect --batch-id batch_...
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

from generate_stories_openrouter import completed_task_ids, parse_stories

ROOT = Path(__file__).resolve().parents[1]
SPEC_PATH = ROOT / "data" / "story_gen" / "spec.json"
STATE_DIR = ROOT / "data" / "story_gen" / "batch_runs"


def api_request(method: str, url: str, api_key: str, body: dict | None = None) -> dict:
    data = json.dumps(body, ensure_ascii=False).encode("utf-8") if body is not None else None
    request = Request(
        url,
        data=data,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method=method,
    )
    try:
        with urlopen(request, timeout=120) as response:
            return json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"OpenRouter HTTP {exc.code}: {detail}") from exc
    except (URLError, TimeoutError) as exc:
        raise RuntimeError(f"OpenRouter {method} request failed: {exc}") from exc


def read_tasks(path: Path, language: str, emotion: str | None) -> list[dict]:
    tasks = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    tasks = [task for task in tasks if task.get("language", "en") == language]
    if emotion:
        tasks = [task for task in tasks if task["emotion"].casefold() == emotion.casefold()]
        if not tasks:
            raise ValueError(f"unknown emotion {emotion!r}; check the task manifest")
    return tasks


def submit(args: argparse.Namespace, generation: dict, api_key: str) -> None:
    if args.pilot_short:
        suffix = f"_{args.emotion.casefold()}" if args.emotion else ""
        tasks_path = args.tasks or ROOT / "data" / "story_gen" / f"tasks_short_pilot_{args.language}{suffix}.jsonl"
        output_path = args.output or ROOT / "data" / "stories_short_pilot" / f"{args.language}.jsonl"
    else:
        tasks_path = args.tasks or ROOT / "data" / "story_gen" / f"tasks_3_per_topic_{args.language}.jsonl"
        output_path = args.output or ROOT / "data" / "stories_3_per_topic" / f"{args.language}.jsonl"

    if not tasks_path.exists():
        raise ValueError(f"task manifest not found: {tasks_path}; run prepare_story_generation.py first")
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit must be at least 1")

    tasks = read_tasks(tasks_path, args.language, args.emotion)
    if not tasks:
        raise ValueError(f"no tasks found in {tasks_path}")
    stories_per_task = int(tasks[0]["n_stories"])
    if any(int(task["n_stories"]) != stories_per_task for task in tasks):
        raise ValueError("all tasks in a batch must request the same number of stories")
    done = completed_task_ids(output_path, stories_per_task)
    pending = [task for task in tasks if task["task_id"] not in done]
    if args.limit is not None:
        pending = pending[:args.limit]
    if not pending:
        print(f"No pending tasks; all {len(tasks)} tasks are already in {output_path}")
        return

    model = args.model or generation["batch_model"]
    batch_url = generation["batch_api_endpoint"]
    # OpenRouter requires endpoint/model before requests in the serialized body.
    payload = {
        "endpoint": "/v1/chat/completions",
        "model": model,
        "completion_window": "24h",
        "requests": [
            {
                "custom_id": task["task_id"],
                "body": {"messages": [{"role": "user", "content": task["prompt"]}]},
            }
            for task in pending
        ],
    }
    print(f"Submitting {len(pending)} topic requests ({len(pending) * stories_per_task} stories) using {model}")
    batch = api_request("POST", batch_url, api_key, payload)
    batch_id = batch.get("id")
    if not batch_id:
        raise RuntimeError(f"OpenRouter response did not include a batch ID: {batch}")

    STATE_DIR.mkdir(parents=True, exist_ok=True)
    state = {
        "batch_id": batch_id,
        "model": model,
        "language": args.language,
        "stories_per_task": stories_per_task,
        "output_path": str(output_path.resolve()),
        "tasks": [
            {key: task[key] for key in ("task_id", "emotion", "topic", "language", "n_stories")}
            for task in pending
        ],
    }
    state_path = STATE_DIR / f"{batch_id}.json"
    state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Batch {batch_id}: {batch.get('status', 'unknown')} ({len(pending)} requests)")
    print(f"Local batch record: {state_path}")


def load_batch_state(batch_id: str) -> dict:
    path = STATE_DIR / f"{Path(batch_id).name}.json"
    if not path.exists():
        raise ValueError(f"local batch record not found: {path}")
    state = json.loads(path.read_text(encoding="utf-8"))
    if state.get("batch_id") != batch_id:
        raise ValueError(f"batch ID in {path} does not match {batch_id}")
    return state


def get_batch(batch_id: str, api_key: str) -> dict:
    base_url = json.loads(SPEC_PATH.read_text(encoding="utf-8"))["generation"]["batch_api_endpoint"]
    return api_request("GET", f"{base_url}/{quote(batch_id, safe='')}", api_key)


def print_status(batch: dict) -> None:
    counts = batch.get("request_counts") or {}
    print(
        f"{batch.get('id')}: {batch.get('status')} — "
        f"total={counts.get('total', '?')}, completed={counts.get('completed', '?')}, "
        f"failed={counts.get('failed', '?')}"
    )
    if batch.get("error"):
        print(f"Batch error: {batch['error']}")


def status(args: argparse.Namespace, api_key: str) -> None:
    load_batch_state(args.batch_id)
    while True:
        batch = get_batch(args.batch_id, api_key)
        print_status(batch)
        if not args.wait or batch.get("status") in {"completed", "failed", "expired", "cancelled"}:
            if batch.get("status") == "completed":
                if args.collect:
                    collect(argparse.Namespace(batch_id=args.batch_id), api_key)
                else:
                    print(f"Collect results with: python scripts/generate_stories_openrouter_batch.py collect --batch-id {args.batch_id}")
            return
        time.sleep(args.poll_interval)


def collect(args: argparse.Namespace, api_key: str) -> None:
    state = load_batch_state(args.batch_id)
    batch = get_batch(args.batch_id, api_key)
    print_status(batch)
    if batch.get("status") != "completed":
        raise ValueError(f"batch is not completed yet (status={batch.get('status')}); collect it after completion")
    results = batch.get("results")
    if not isinstance(results, list):
        raise ValueError("completed batch response did not include inline results")

    tasks_by_id = {task["task_id"]: task for task in state["tasks"]}
    output_path = Path(state["output_path"])
    existing = completed_task_ids(output_path, int(state["stories_per_task"]))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    failures: list[dict] = []
    returned_ids: set[str] = set()
    collected_tasks = 0
    stories_written = 0
    with output_path.open("a", encoding="utf-8") as output:
        for result in results:
            task_id = result.get("custom_id")
            if task_id:
                returned_ids.add(task_id)
            task = tasks_by_id.get(task_id)
            if task is None:
                failures.append({"custom_id": task_id, "error": "unknown custom_id in batch results"})
                continue
            if task_id in existing:
                continue
            response = result.get("response") or {}
            body = response.get("body") or {}
            status_code = response.get("status_code") or 500
            if result.get("error") or status_code >= 400:
                failures.append({"task_id": task_id, "error": result.get("error") or body or response})
                continue
            try:
                message = body["choices"][0]["message"]["content"]
                if not isinstance(message, str) or not message.strip():
                    raise ValueError("OpenRouter returned empty or non-text content")
                stories = parse_stories(message, task)
            except (KeyError, TypeError, ValueError) as exc:
                failures.append({"task_id": task_id, "error": str(exc), "body": body})
                continue

            rows = []
            for story in stories:
                row = {
                    "task_id": task_id,
                    "story_index": story["story_index"],
                    "emotion": task["emotion"],
                    "topic": task["topic"],
                    "language": task["language"],
                    "text": story["text"].strip(),
                    "provider": "openrouter-batch",
                    "model": body.get("model", state["model"]),
                    "generation_id": body.get("id"),
                    "usage": body.get("usage"),
                    "batch_id": args.batch_id,
                }
                rows.append(json.dumps(row, ensure_ascii=False) + "\n")
            output.write("".join(rows))
            output.flush()
            existing.add(task_id)
            collected_tasks += 1
            stories_written += len(stories)

    for task_id in tasks_by_id.keys() - returned_ids:
        failures.append({"task_id": task_id, "error": "batch results did not include this request"})

    error_path = STATE_DIR / f"{args.batch_id}_errors.jsonl"
    if failures:
        error_path.write_text("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in failures), encoding="utf-8")
        print(f"{len(failures)} results failed validation or generation; details: {error_path}")
        print("They remain pending in the normal generator and can be retried from the saved story output.")
    else:
        error_path.write_text("", encoding="utf-8")
    print(f"Collected {stories_written} stories from {collected_tasks} topic requests to {output_path}")


def recover_errors(args: argparse.Namespace) -> None:
    """Recover stored model responses locally without sending new requests."""
    state = load_batch_state(args.batch_id)
    error_path = STATE_DIR / f"{args.batch_id}_errors.jsonl"
    if not error_path.exists():
        raise ValueError(f"batch error report not found: {error_path}")
    failures_in = [
        json.loads(line)
        for line in error_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    tasks_by_id = {task["task_id"]: task for task in state["tasks"]}
    output_path = Path(state["output_path"])
    existing = completed_task_ids(output_path, int(state["stories_per_task"]))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    remaining: list[dict] = []
    recovered_tasks = 0
    stories_written = 0

    with output_path.open("a", encoding="utf-8") as output:
        for failure in failures_in:
            task_id = failure.get("task_id")
            task = tasks_by_id.get(task_id)
            body = failure.get("body") or {}
            if not task or task_id in existing:
                if not task_id or task_id not in existing:
                    remaining.append(failure)
                continue
            try:
                message = body["choices"][0]["message"]["content"]
                if not isinstance(message, str) or not message.strip():
                    raise ValueError("saved response has empty or non-text content")
                stories = parse_stories(message, task)
            except (KeyError, TypeError, ValueError) as exc:
                failure["recovery_error"] = str(exc)
                remaining.append(failure)
                continue

            for story in stories:
                row = {
                    "task_id": task_id,
                    "story_index": story["story_index"],
                    "emotion": task["emotion"],
                    "topic": task["topic"],
                    "language": task["language"],
                    "text": story["text"].strip(),
                    "provider": "openrouter-batch",
                    "model": body.get("model", state["model"]),
                    "generation_id": body.get("id"),
                    "usage": body.get("usage"),
                    "batch_id": args.batch_id,
                }
                output.write(json.dumps(row, ensure_ascii=False) + "\n")
            output.flush()
            existing.add(task_id)
            recovered_tasks += 1
            stories_written += len(stories)

    error_path.write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in remaining),
        encoding="utf-8",
    )
    if remaining:
        print(f"{len(remaining)} failures could not be recovered locally; details remain in {error_path}")
    else:
        print("All stored response failures were recovered.")
    print(f"Recovered {stories_written} stories from {recovered_tasks} topic requests to {output_path}")


def main() -> None:
    generation = json.loads(SPEC_PATH.read_text(encoding="utf-8"))["generation"]
    parser = argparse.ArgumentParser(description="Manage asynchronous story-generation batches through OpenRouter.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    submit_parser = subparsers.add_parser("submit", help="submit pending story requests as one OpenRouter batch")
    submit_parser.add_argument("--language", choices=generation["supported_languages"], default="en")
    submit_parser.add_argument("--emotion", help="submit only this emotion")
    submit_parser.add_argument("--pilot-short", action="store_true", help="use the 50-topic, one-story pilot manifest")
    submit_parser.add_argument("--tasks", type=Path, help="JSONL prompt manifest")
    submit_parser.add_argument("--output", type=Path, help="story output JSONL path")
    submit_parser.add_argument("--limit", type=int, help="maximum pending topic requests (useful for a small batch trial)")
    submit_parser.add_argument("--model", help=f"batch model slug (default: {generation['batch_model']})")

    for name, help_text in (
        ("status", "check batch progress"),
        ("collect", "append completed batch results to the story JSONL output"),
    ):
        command_parser = subparsers.add_parser(name, help=help_text)
        command_parser.add_argument("--batch-id", required=True)
        if name == "status":
            command_parser.add_argument("--wait", action="store_true", help="poll until the batch reaches a terminal state")
            command_parser.add_argument("--poll-interval", type=int, default=60, help="seconds between status requests")
            command_parser.add_argument("--collect", action="store_true", help="collect results automatically when completed (requires --wait)")
    recover_parser = subparsers.add_parser("recover-errors", help="recover saved model responses from the local error report")
    recover_parser.add_argument("--batch-id", required=True)

    args = parser.parse_args()
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if args.command != "recover-errors" and not api_key:
        parser.error("set OPENROUTER_API_KEY in the environment")
    if args.command == "submit":
        submit(args, generation, api_key)
    elif args.command == "status":
        if args.poll_interval < 1:
            parser.error("--poll-interval must be at least 1")
        if args.collect and not args.wait:
            parser.error("--collect requires --wait")
        status(args, api_key)
    elif args.command == "recover-errors":
        recover_errors(args)
    else:
        collect(args, api_key)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(1)
