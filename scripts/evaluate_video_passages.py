"""Summarize a manually reviewed video at the vehicle-passage level.

The private passage manifest is built by inspecting the source video. Each
row lists sampled frames in which that vehicle's plate was visible. Optional
x bounds disambiguate vehicles in the same frame.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from backend.services.plate_utils import is_valid_plate


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def evaluate_passages(
    passages: list[dict[str, str]],
    detections: list[dict[str, str]],
    readings: list[dict[str, str]],
) -> dict[str, object]:
    if len(detections) != len(readings):
        raise ValueError("Detections and OCR readings must have the same row count")
    if not passages:
        raise ValueError("The reviewed passage manifest is empty")
    for detection, reading in zip(detections, readings, strict=True):
        if detection["frame"] != reading["frame"]:
            raise ValueError("Detections and OCR readings are not aligned")

    seen_ids: set[str] = set()
    confirmed = detected = exact_passages = valid_rows = exact_rows = 0
    illegible = 0
    for passage in passages:
        passage_id = passage["passage_id"]
        if passage_id in seen_ids:
            raise ValueError(f"Duplicate passage ID: {passage_id}")
        seen_ids.add(passage_id)
        frames = set(passage["frames"].split("|"))
        if not frames or "" in frames:
            raise ValueError(f"No frames for passage {passage_id}")
        status = passage["status"]
        expected = passage["expected"]
        if status == "confirmed":
            if not is_valid_plate(expected):
                raise ValueError(f"Invalid reference plate for {passage_id}")
            confirmed += 1
        elif status == "illegible":
            if expected:
                raise ValueError(f"Illegible passage {passage_id} has a reference text")
            illegible += 1
        else:
            raise ValueError(f"Unknown review status for {passage_id}: {status}")

        x_min = int(passage.get("x_min") or 0)
        x_max = int(passage.get("x_max") or 10**9)
        matching = [reading for detection, reading in zip(detections, readings, strict=True)
                    if detection["frame"] in frames
                    and x_min <= int(detection["x1"]) < x_max]
        detected += bool(matching)
        if status == "confirmed":
            exact_passages += any(row["normalized_text"] == expected for row in matching)
            valid = [row for row in matching if row["valid_plate"] == "True"]
            valid_rows += len(valid)
            exact_rows += sum(row["normalized_text"] == expected for row in valid)

    return {
        "passages_reviewed": len(passages),
        "confirmed_text": confirmed,
        "illegible_text": illegible,
        "passages_with_detection": detected,
        "confirmed_passages_with_exact_reading": exact_passages,
        "valid_format_rows_in_confirmed_passages": valid_rows,
        "exact_rows_in_confirmed_passages": exact_rows,
        "scope": "manually selected visible passages at the sampled frame rate",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--passages", type=Path, required=True)
    parser.add_argument("--detections", type=Path, required=True)
    parser.add_argument("--readings", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summary = evaluate_passages(
        read_csv(args.passages), read_csv(args.detections), read_csv(args.readings)
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
