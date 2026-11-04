#!/usr/bin/env python3
"""Download the book's MATH train/test split into assets/.

Run: uv run src/download_math_dataset.py
Train: 12,000 MATH problems excluding MATH-500. Test: 500 MATH-500 problems.
These are Raschka's prepared splits, not the original 7,500/5,000 split.

Sources and filenames follow Sebastian Raschka's load_math_train (ch06.py)
and load_math500_test (ch03.py), Apache-2.0:
https://github.com/rasbt/reasoning-from-scratch/tree/
a788466dc85cfe8617b6c0b809ed4ab9084485de/reasoning_from_scratch
Local implementation uses the standard library and validates downloaded JSON.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
import sys
from urllib.request import urlopen


if __package__:
    from .math_types import MathExample
else:
    from math_types import MathExample


@dataclass(frozen=True)
class DatasetSource:
    expected_count: int
    urls: tuple[str, ...]


ASSETS_DIR = Path(__file__).resolve().parents[1] / "assets"
DATASETS = {
    "math_train.json": DatasetSource(
        expected_count=12_000,
        urls=(
            "https://raw.githubusercontent.com/rasbt/math_full_minus_math500/refs/heads/main/math_full_minus_math500.json",
            "https://f001.backblazeb2.com/file/reasoning-from-scratch/MATH/math_full_minus_math500.json",
        ),
    ),
    "math500_test.json": DatasetSource(
        expected_count=500,
        urls=(
            "https://raw.githubusercontent.com/rasbt/reasoning-from-scratch/"
            "a788466dc85cfe8617b6c0b809ed4ab9084485de/ch03/01_main-chapter-code/math500_test.json",
        ),
    ),
}
REQUIRED_FIELDS = {"problem", "solution", "answer", "level", "unique_id"}


def difficulty_label(row: MathExample) -> str:
    # Preserve source data: train uses "Level N" (or "Level ?"), test uses ints.
    return str(row["level"]).removeprefix("Level ")


def validate(data: object, expected_count: int) -> list[MathExample]:
    if not isinstance(data, list) or len(data) != expected_count:
        raise ValueError(f"Expected a JSON list of {expected_count} problems")
    for index, row in enumerate(data):
        if not isinstance(row, dict) or not REQUIRED_FIELDS <= row.keys():
            raise ValueError(f"Problem {index} is missing required fields")
        for field in ("problem", "solution"):
            if not isinstance(row[field], str) or not row[field].strip():
                raise ValueError(f"Problem {index}: {field} must be a nonempty string")
        # The author's train JSON contains four empty extracted answers.
        if not isinstance(row["answer"], str):
            raise ValueError(f"Problem {index}: answer must be a string")
        subject = row.get("subject", row.get("type"))
        if not isinstance(subject, str) or not subject.strip():
            raise ValueError(f"Problem {index}: missing subject/type")
        if difficulty_label(row) not in {"1", "2", "3", "4", "5", "?"}:
            raise ValueError(f"Problem {index}: unrecognized difficulty level")
    return data


def load_or_download(
    filename: str, source: DatasetSource, *, force: bool = False
) -> list[MathExample]:
    destination = ASSETS_DIR / filename
    if destination.is_file() and not force:
        try:
            data = validate(
                json.loads(destination.read_text(encoding="utf-8")), source.expected_count
            )
            print(f"Cached: {destination} ({len(data)} problems)")
            return data
        except (ValueError, UnicodeError) as error:
            print(f"Invalid cached file, downloading again: {error}", file=sys.stderr)

    errors = []
    for url in source.urls:
        print(f"Downloading: {url}", flush=True)
        try:
            with urlopen(url, timeout=60) as response:
                data = validate(json.load(response), source.expected_count)
        except (OSError, ValueError) as error:
            errors.append(f"{url}: {error}")
            print(f"Download failed: {error}", file=sys.stderr)
            continue

        temporary = destination.with_suffix(".json.part")
        try:
            temporary.write_text(
                json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)
        print(f"Saved: {destination} ({len(data)} problems)")
        return data
    raise RuntimeError("All sources failed:\n" + "\n".join(errors))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--force", action="store_true", help="Download again even if valid files exist"
    )
    args = parser.parse_args()
    try:
        ASSETS_DIR.mkdir(parents=True, exist_ok=True)
        datasets = {
            name: load_or_download(filename=name, source=source, force=args.force)
            for name, source in DATASETS.items()
        }
        train_problems = {row["problem"] for row in datasets["math_train.json"]}
        test_problems = {row["problem"] for row in datasets["math500_test.json"]}
        overlap = train_problems & test_problems
        if overlap:
            raise ValueError(f"Train/test overlap: {len(overlap)} identical problem statements")
        print("\nTrain/test overlap by exact problem text: 0")
        for name, rows in datasets.items():
            levels = dict(sorted(Counter(difficulty_label(row) for row in rows).items()))
            print(f"{name}: {len(rows)} problems; counts by difficulty: {levels}")
            empty_answers = sum(not row["answer"].strip() for row in rows)
            print(f"  Empty reference answers: {empty_answers} (source records preserved)")
    except (OSError, ValueError, RuntimeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nDownload interrupted.", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
