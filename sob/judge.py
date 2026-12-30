"""Pair each gold value with the model value that means the same, for Meaning Match.

Usage
-----
    python -m sob.judge data/audio_responses/response_X_audio.jsonl matches.jsonl
    python evaluate.py data/audio_responses/response_X_audio.jsonl --meaning-matches matches.jsonl
"""

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import anthropic
from dotenv import load_dotenv

from evaluate import flatten_leaf_paths
from sob.common.serialization import write_jsonl
from utils.logger import logger

load_dotenv()

JUDGE_MODEL = "claude-sonnet-5-6"
JUDGE_PROMPT = """Two people extracted the same JSON fields from one meeting. Pair each GOLD value with the ANSWER value that gives the same information.

- Ignore list order and index. First pair list items that describe the same thing, then compare the fields inside paired items. Fields of unpaired items have no match.
- Both values must be for the same field role, for example assignee with assignee.
- Match: wording, word form, abbreviation or level of phrasing differs but a careful grader would accept one for the other.
- No match: a different person, number, option or fact, or one value is materially broader, narrower or missing a detail the other states.
- Use each id at most once. Leave out values with no match."""
MATCH_SCHEMA = {
    "type": "object",
    "properties": {
        "matches": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "gold": {"type": "integer"},
                    "answer": {"type": "integer"},
                },
                "required": ["gold", "answer"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["matches"],
    "additionalProperties": False,
}


def _sheet(title: str, leaves: dict) -> str:
    lines = [
        f"{i} | {path} | {json.dumps(value, ensure_ascii=False)}"
        for i, (path, value) in enumerate(leaves.items())
    ]
    return f"{title}\n" + "\n".join(lines)


def judge_record(client: anthropic.Anthropic, record: dict) -> dict:
    record_id = record["metadata"]["record_id"]
    gold = flatten_leaf_paths(record["output"]["ground_truth"])
    answer = flatten_leaf_paths(record["output"]["candidate_response"])
    if not answer:
        return {"record_id": record_id, "matches": []}

    response = client.messages.create(
        model=JUDGE_MODEL,
        max_tokens=16000,
        system=JUDGE_PROMPT,
        messages=[
            {
                "role": "user",
                "content": f"Question: {record['input']['question']}\n\n"
                f"{_sheet('GOLD', gold)}\n\n{_sheet('ANSWER', answer)}",
            }
        ],
        output_config={"format": {"type": "json_schema", "schema": MATCH_SCHEMA}},
    )
    if response.stop_reason != "end_turn":
        raise RuntimeError(f"Judge stopped with {response.stop_reason} on {record_id}")

    text = next(block.text for block in response.content if block.type == "text")
    gold_paths, answer_paths = list(gold), list(answer)
    pairs = [(m["gold"], m["answer"]) for m in json.loads(text)["matches"]]
    if any(len(set(ids)) != len(ids) for ids in zip(*pairs)):
        raise RuntimeError(f"Judge used an id twice on {record_id}")
    return {
        "record_id": record_id,
        "matches": [[gold_paths[g], answer_paths[a]] for g, a in pairs],
        "input_tokens": response.usage.input_tokens,
        "output_tokens": response.usage.output_tokens,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("responses", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--max-workers", type=int, default=10)
    args = parser.parse_args()

    records = [
        json.loads(line)
        for line in args.responses.read_text(encoding="utf-8").splitlines()
    ]
    client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    with ThreadPoolExecutor(max_workers=args.max_workers) as pool:
        rows = list(pool.map(lambda r: judge_record(client, r), records))
    write_jsonl(args.output, rows)
    logger.info(f"Saved {len(rows)} judged records to {args.output}")


if __name__ == "__main__":
    main()
