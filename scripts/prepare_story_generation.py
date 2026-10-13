"""Expand the paper's emotion × topic plan into one prompt per topic cell.

Usage:
    python scripts/prepare_story_generation.py
    python scripts/prepare_story_generation.py --language bn

The script prepares model prompts; it does not call a generation service.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC_PATH = ROOT / "data" / "story_gen" / "spec.json"
EMOTIONS_PATH = ROOT / "data" / "emotions_core20.json"
TOPICS_PATH = ROOT / "topics.txt"
PROMPT_PATH = ROOT / "main_paper_prompt.txt"
DEFAULT_OUTPUT = ROOT / "data" / "story_gen" / "tasks_3_per_topic_en.jsonl"
LEXICON_DIR = ROOT / "data" / "story_gen" / "lexicons"
LANGUAGE_NAMES = {"es": "Spanish", "hi": "Hindi", "bn": "Bengali", "zh": "Chinese"}

LANGUAGE_INSTRUCTIONS = {
    "es": (
        "Write naturally and idiomatically in Spanish. Write each story itself in Spanish; "
        "keep the JSON keys, emotion label, topic value, and structure exactly as requested."
    ),
    "hi": (
        "Write naturally and idiomatically in Hindi, using Devanagari script. Write each story itself in Hindi; "
        "keep the JSON keys, emotion label, topic value, and structure exactly as requested."
    ),
    "bn": (
        "Write naturally and idiomatically in Bangla (Bengali), using Bengali script. Write each story itself in Bangla; "
        "keep the JSON keys, emotion label, topic value, and structure exactly as requested."
    ),
    "zh": (
        "Write naturally and idiomatically in Simplified Chinese, using Simplified Chinese characters. "
        "Write each story itself in Simplified Chinese; keep the JSON keys, emotion label, topic value, "
        "and structure exactly as requested."
    ),
}


def build_tasks(language: str = "en", emotion_filter: str | None = None,
                short_pilot: bool = False) -> list[dict[str, str | int]]:
    spec = json.loads(SPEC_PATH.read_text(encoding="utf-8"))
    supported = set(spec["generation"]["supported_languages"])
    if language not in supported:
        raise ValueError(f"language must be one of {', '.join(sorted(supported))}")
    generation = spec["generation"]
    pilot = generation["short_pilot"]
    topic_count = pilot["topics_per_emotion"] if short_pilot else generation["topics_per_emotion"]
    stories_per_task = pilot["stories_per_emotion_topic"] if short_pilot else generation["stories_per_emotion_topic"]
    topics = [line.strip() for line in TOPICS_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(topics) < topic_count:
        raise ValueError(f"{TOPICS_PATH} has {len(topics)} topics; need at least {topic_count}")
    topics = topics[:topic_count]
    emotions = [(i, item["name"]) for i, item in enumerate(json.loads(EMOTIONS_PATH.read_text(encoding="utf-8")))]
    if emotion_filter:
        emotions = [(i, name) for i, name in emotions if name.casefold() == emotion_filter.casefold()]
        if not emotions:
            raise ValueError(f"unknown emotion: {emotion_filter}")
    template = PROMPT_PATH.read_text(encoding="utf-8").strip()
    lexicon_path = LEXICON_DIR / f"{language}.json"
    lexicon = json.loads(lexicon_path.read_text(encoding="utf-8")) if language != "en" else {}
    tasks = []

    for emotion_index, emotion in emotions:
        for topic_index, topic in enumerate(topics):
            prompt = template.replace("{n_stories}", str(stories_per_task))
            prompt = prompt.replace("{topic}", topic).replace("{emotion}", emotion)
            prompt = prompt.replace("{language}", language)
            if short_pilot:
                # The paper prompt always requests three outputs. For the
                # one-story pilot, keep its emotion/style instructions but
                # replace the multi-story output contract explicitly.
                prompt = prompt.replace(
                    "Return exactly three lines of valid JSON, one story per line, and nothing else:\n"
                    '{"emotion":"' + emotion + '","topic":"' + topic + '","story_index":1,"language":"' + language + '","text":"..."}\n'
                    '{"emotion":"' + emotion + '","topic":"' + topic + '","story_index":2,"language":"' + language + '","text":"..."}\n'
                    '{"emotion":"' + emotion + '","topic":"' + topic + '","story_index":3,"language":"' + language + '","text":"..."}',
                    "Return exactly one line of valid JSON, and nothing else:\n"
                    '{"emotion":"' + emotion + '","topic":"' + topic + '","story_index":1,"language":"' + language + '","text":"..."}',
                )
                prompt = prompt.replace(
                    "The paragraphs should each be a fresh start, with no continuity. Try to make them\n"
                    "diverse and not use the same turns of phrase. Across the different stories,\n"
                    "use a mix of third-person narration and first-person narration.",
                    "Write a self-contained story in one paragraph.",
                )
            if language != "en":
                prompt = (
                    LANGUAGE_INSTRUCTIONS[language] + "\n\n"
                    + prompt
                )
                terms = list(dict.fromkeys(lexicon.get(emotion, [])))
                forbidden_line = (
                    f"IMPORTANT: You must NEVER use the word ‘{emotion}‘ or any direct synonyms of it in\n"
                    "the stories. Instead, convey the emotion ONLY through:"
                )
                localized_forbidden_line = (
                    f"IMPORTANT: Never use the English word ‘{emotion}‘ or its direct English synonyms, "
                    f"or any of these {LANGUAGE_NAMES[language]} emotion words or direct synonyms in any story: "
                    f"{', '.join(terms)}. Instead, convey the emotion ONLY through:"
                )
                prompt = prompt.replace(forbidden_line, localized_forbidden_line)
            tasks.append(
                {
                    "task_id": (
                        f"shortpilot-{language}-{emotion_index:02d}-{topic_index:02d}"
                        if short_pilot else f"v2-{language}-{emotion_index:02d}-{topic_index:02d}"
                    ),
                    "emotion": emotion,
                    "topic": topic,
                    "language": language,
                    "n_stories": stories_per_task,
                    "prompt": prompt,
                }
            )

    expected = len(emotions) * topic_count
    if len(tasks) != expected:
        raise AssertionError(f"built {len(tasks)} tasks; expected {expected}")
    return tasks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    supported = json.loads(SPEC_PATH.read_text(encoding="utf-8"))["generation"]["supported_languages"]
    parser.add_argument("--language", choices=supported, default="en", help="story output language")
    parser.add_argument("--emotion", help="prepare only this emotion")
    parser.add_argument("--pilot-short", action="store_true", help="first 50 topics, one short story per topic")
    parser.add_argument("--output", type=Path, help="JSONL path for expanded prompts")
    args = parser.parse_args()

    if args.pilot_short:
        suffix = f"_{args.emotion.casefold()}" if args.emotion else ""
        output = args.output or ROOT / "data" / "story_gen" / f"tasks_short_pilot_{args.language}{suffix}.jsonl"
    else:
        output = args.output or DEFAULT_OUTPUT.with_name(f"tasks_3_per_topic_{args.language}.jsonl")
    tasks = build_tasks(args.language, args.emotion, args.pilot_short)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        "".join(json.dumps(task, ensure_ascii=False) + "\n" for task in tasks),
        encoding="utf-8",
    )
    print(f"Wrote {len(tasks)} {args.language} story-generation prompts to {output}")


if __name__ == "__main__":
    main()
