"""Generate the prepared story tasks through OpenRouter.

Usage:
    export OPENROUTER_API_KEY=...
    python scripts/generate_stories_openrouter.py --limit 1
    python scripts/generate_stories_openrouter.py

Results are appended after each successful request. Existing task IDs are
skipped, so rerunning the command resumes an interrupted batch.
"""

from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from collections import defaultdict
import json
import os
import re
import sys
import time
import unicodedata
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[1]
SPEC_PATH = ROOT / "data" / "story_gen" / "spec.json"
TASKS_PATH = ROOT / "data" / "story_gen" / "tasks_3_per_topic_en.jsonl"
DEFAULT_OUTPUT = ROOT / "data" / "stories_3_per_topic" / "en.jsonl"


def strip_invisible_format_chars_outside_strings(content: str) -> str:
    """Remove stray Unicode formatting controls without changing story text."""
    output = []
    in_string = False
    escaped = False
    for char in content:
        if not in_string and unicodedata.category(char) == "Cf":
            continue
        output.append(char)
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
        elif char == '"':
            in_string = True
    return "".join(output)


def parse_stories(message: str, task: dict) -> list[dict]:
    content = message.strip()
    if content.startswith("```"):
        content = re.sub(r"^```(?:jsonl?|JSONL?)?\s*|\s*```$", "", content, flags=re.MULTILINE).strip()
    # Repair an occasional duplicated closing quote from otherwise complete
    # model JSON, then accept commas or semicolons between JSONL-style objects.
    content = re.sub(r'(?<!\\)""(?=\s*})', '"', content)
    # The model has also omitted the comma between the final index and the
    # language field in a record; normalize that specific field boundary.
    content = re.sub(r'("story_index"\s*:\s*\d+)\s*("language"\s*:)', r'\1,\2', content)
    # One batch response duplicated the index and language fields in the
    # third object, with a stray quote after the duplicate index value.
    # Keep the first valid metadata pair and remove only the malformed repeat.
    content = re.sub(
        r'("story_index"\s*:\s*(\d+)\s*,\s*"language"\s*:\s*"([^"]+)")'
        r'\s*,\s*"story_index"\s*:\s*\2"\s*,\s*"language"\s*:\s*"\3"\s*,\s*"text"\s*:',
        r'\1,"text":',
        content,
    )
    # Hindi batch responses occasionally ended a text value with a curly
    # closing quote, or inserted a stray token between complete objects.
    content = re.sub(r'([\u0900-\u097f।])[“”](?=\s*})', r'\1"', content)
    # A Hindi response occasionally joined all records into one object by
    # omitting the closing brace before the next story_index field.
    content = re.sub(
        r'("text"\s*:\s*"(?:\\.|[^"\\])*")\s*,\s*"story_index"\s*:',
        r'\1}\n{"story_index":',
        content,
    )
    content = re.sub(
        r'("text"\s*:\s*"(?:\\.|[^"\\])*")\s+[^\s{}]+\s*}',
        r'\1}',
        content,
    )
    content = re.sub(r'("text"\s*:\s*"(?:\\.|[^"\\])*"?)\*+\s*}', r'\1}', content)
    content = re.sub(r'\*+\s*$', '', content)
    content = strip_invisible_format_chars_outside_strings(content)

    try:
        decoded = json.loads(content)
    except json.JSONDecodeError:
        # Some model responses separate otherwise valid JSON objects with
        # commas instead of emitting strict JSONL. Decode the objects in
        # sequence so both formats are accepted.
        decoder = json.JSONDecoder()
        decoded = []
        position = 0
        while position < len(content):
            while position < len(content) and (content[position].isspace() or content[position] in ",;}"):
                position += 1
            if position >= len(content):
                break
            try:
                item, position = decoder.raw_decode(content, position)
            except json.JSONDecodeError as exc:
                # Skip non-JSON model debris between objects and resume at
                # the next object. The completeness checks below still ensure
                # every required story index was recovered.
                next_object = content.find("{", position + 1)
                if next_object >= 0:
                    position = next_object
                    continue
                line_number = content.count("\n", 0, exc.pos) + 1
                raise ValueError(f"Invalid JSON story on line {line_number} for {task['task_id']}") from exc
            decoded.append(item)

    if isinstance(decoded, dict):
        decoded = [decoded]
    if not isinstance(decoded, list):
        raise ValueError(f"Expected JSON story objects for {task['task_id']}")

    stories = []
    for line_number, story in enumerate(decoded, 1):
        if not isinstance(story, dict):
            raise ValueError(f"Story line {line_number} is not a JSON object for {task['task_id']}")
        # Occasionally the model emits an empty metadata-only stub directly
        # before the complete record. Ignore the stub; the index/count checks
        # below still require a complete story for every expected index.
        if not story.get("text"):
            continue
        if not isinstance(story["text"], str):
            raise ValueError(f"Story line {line_number} has no text for {task['task_id']}")
        try:
            story_index = int(story["story_index"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Story line {line_number} has invalid story_index for {task['task_id']}") from exc
        if any(existing["story_index"] == story_index for existing in stories):
            raise ValueError(f"Duplicate story_index {story_index} for {task['task_id']}")
        story["story_index"] = story_index
        # This response belongs to one known task; use canonical manifest
        # metadata instead of rejecting harmless model changes to JSON fields.
        story["emotion"] = task["emotion"]
        story["topic"] = task["topic"]
        story["language"] = task["language"]
        stories.append(story)

    expected = task["n_stories"]
    if len(stories) != expected or {s["story_index"] for s in stories} != set(range(1, expected + 1)):
        raise ValueError(f"Expected stories indexed 1–{expected} for {task['task_id']}; got {len(stories)}")
    return stories


def request_stories(task: dict, *, api_key: str, endpoint: str, model: str,
                    timeout: int, retries: int) -> tuple[list[dict], dict]:
    payload = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": task["prompt"]}],
    }).encode("utf-8")
    request = Request(
        endpoint,
        data=payload,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )

    for attempt in range(retries + 1):
        try:
            with urlopen(request, timeout=timeout) as response:
                body = json.loads(response.read().decode("utf-8"))
            message = body["choices"][0]["message"]["content"]
            if not isinstance(message, str) or not message.strip():
                raise ValueError(f"OpenRouter returned empty or non-text content for {task['task_id']}")
            return parse_stories(message, task), body
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            retryable = exc.code == 429 or 500 <= exc.code < 600
            if not retryable or attempt >= retries:
                raise RuntimeError(f"OpenRouter HTTP {exc.code}: {detail}") from exc
        except (URLError, TimeoutError) as exc:
            if attempt >= retries:
                raise RuntimeError(f"OpenRouter request failed: {exc}") from exc
        time.sleep(min(2 ** attempt, 30))

    raise AssertionError("retry loop exited unexpectedly")


def completed_task_ids(path: Path, stories_per_task: int) -> set[str]:
    if not path.exists():
        return set()
    indexes_by_task: dict[str, set[int]] = defaultdict(set)
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON in {path}, line {line_number}") from exc
        if row.get("task_id") and row.get("story_index") is not None:
            try:
                indexes_by_task[row["task_id"]].add(int(row["story_index"]))
            except (TypeError, ValueError):
                continue
    expected_indexes = set(range(1, stories_per_task + 1))
    return {task_id for task_id, indexes in indexes_by_task.items() if indexes == expected_indexes}


def main() -> None:
    spec = json.loads(SPEC_PATH.read_text(encoding="utf-8"))
    generation = spec["generation"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--language",
        choices=generation["supported_languages"],
        default="en",
        help="language of stories to generate",
    )
    parser.add_argument("--pilot-short", action="store_true", help="use the 50-topic, one-story short pilot manifest")
    parser.add_argument("--tasks", type=Path, help="JSONL prompt manifest; defaults to the selected language's manifest")
    parser.add_argument("--output", type=Path, help="JSONL story output; defaults to data/stories_3_per_topic/{language}.jsonl")
    parser.add_argument("--model", default=generation["model"], help="OpenRouter model slug")
    parser.add_argument("--endpoint", default=generation["api_endpoint"], help="OpenRouter chat completions URL")
    parser.add_argument("--emotion", help="generate only this emotion's topic tasks")
    parser.add_argument("--limit", type=int, help="maximum number of new emotion-topic requests to make")
    parser.add_argument("--workers", type=int, default=5, help="number of concurrent OpenRouter requests")
    parser.add_argument("--timeout", type=int, default=180, help="request timeout in seconds")
    parser.add_argument("--retries", type=int, default=5, help="retries for rate limits and transient errors")
    args = parser.parse_args()
    if args.pilot_short:
        suffix = f"_{args.emotion.casefold()}" if args.emotion else ""
        tasks_path = args.tasks or ROOT / "data" / "story_gen" / f"tasks_short_pilot_{args.language}{suffix}.jsonl"
        output_path = args.output or ROOT / "data" / "stories_short_pilot" / f"{args.language}.jsonl"
    else:
        tasks_path = args.tasks or TASKS_PATH.with_name(f"tasks_3_per_topic_{args.language}.jsonl")
        output_path = args.output or (
            DEFAULT_OUTPUT if args.language == "en"
            else DEFAULT_OUTPUT.with_name(f"{args.language}.jsonl")
        )

    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        parser.error("set OPENROUTER_API_KEY in the environment")
    if not tasks_path.exists():
        parser.error(f"task manifest not found: {tasks_path}; run prepare_story_generation.py --language {args.language} first")

    tasks = [json.loads(line) for line in tasks_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    tasks = [task for task in tasks if task.get("language", "en") == args.language]
    if args.emotion:
        tasks = [task for task in tasks if task["emotion"].casefold() == args.emotion.casefold()]
        if not tasks:
            parser.error(f"unknown emotion {args.emotion!r}; check the task manifest")
    stories_per_task = tasks[0]["n_stories"]
    done = completed_task_ids(output_path, stories_per_task)
    pending = [task for task in tasks if task["task_id"] not in done]
    if args.limit is not None:
        if args.limit < 1:
            parser.error("--limit must be at least 1")
        pending = pending[:args.limit]
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    if not pending:
        print(f"No pending tasks; all {len(tasks)} tasks are already in {output_path}")
        return

    output_path.parent.mkdir(parents=True, exist_ok=True)
    task_iter = iter(pending)
    active = {}
    completed = 0
    stories_written = 0
    failures = []

    def submit_one(executor: ThreadPoolExecutor) -> bool:
        try:
            task = next(task_iter)
        except StopIteration:
            return False
        future = executor.submit(
            request_stories,
            task,
            api_key=api_key,
            endpoint=args.endpoint,
            model=args.model,
            timeout=args.timeout,
            retries=args.retries,
        )
        active[future] = task
        return True

    with output_path.open("a", encoding="utf-8") as output:
        with tqdm(total=len(pending), desc="Generating story sets", unit="request") as progress:
            with ThreadPoolExecutor(max_workers=args.workers) as executor:
                for _ in range(min(args.workers, len(pending))):
                    submit_one(executor)

                while active:
                    finished, _ = wait(active, return_when=FIRST_COMPLETED)
                    for future in finished:
                        task = active.pop(future)
                        try:
                            stories, response = future.result()
                        except Exception as exc:
                            failures.append((task["task_id"], str(exc)))
                        else:
                            rows = []
                            for story in stories:
                                row = {
                                    "task_id": task["task_id"],
                                    "story_index": story["story_index"],
                                    "emotion": task["emotion"],
                                    "topic": task["topic"],
                                    "language": task["language"],
                                    "text": story["text"].strip(),
                                    "provider": "openrouter",
                                    "model": response.get("model", args.model),
                                    "generation_id": response.get("id"),
                                    "usage": response.get("usage"),
                                }
                                rows.append(json.dumps(row, ensure_ascii=False) + "\n")
                            output.write("".join(rows))
                            output.flush()
                            completed += 1
                            stories_written += len(stories)
                        progress.update(1)
                        progress.set_postfix(requests=completed, stories=stories_written, failed=len(failures))
                        if not failures:
                            submit_one(executor)

    print(f"Generated {stories_written} stories in {completed} topic requests; output: {output_path}")
    if failures:
        details = "\n".join(f"  {task_id}: {error}" for task_id, error in failures)
        raise RuntimeError(f"{len(failures)} requests failed; successful stories were saved:\n{details}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(1)
