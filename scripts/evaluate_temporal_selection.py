"""Compare fixed, label-blind reading selection rules on reviewed video passages."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2

from backend.services.plate_utils import clean_text, is_valid_plate
from backend.services.recognition import plate_crop_quality
from backend.services.temporal import PlateReading, TemporalPlateAggregator
from scripts.evaluate_video_passages import read_csv


def select_readings(rows: list[PlateReading]) -> dict[str, str]:
    """Select without seeing the reference text. An empty result is a rejection."""
    valid = sorted(
        (row for row in rows if is_valid_plate(row.normalized_text)),
        key=lambda row: (row.frame_index, row.time_seconds),
    )
    if not valid:
        return {key: "" for key in ("first_valid", "best_quality", "best_evidence", "temporal_rank", "two_vote")}
    aggregator = TemporalPlateAggregator()
    vote_groups: dict[str, tuple[int, float, bool]] = {}
    first_two_vote = ""
    for row in valid:
        aggregator.add(row)
        count, previous_time, raw_exact = vote_groups.get(row.normalized_text, (0, row.time_seconds, False))
        if row.time_seconds - previous_time > 3.0:
            count, raw_exact = 0, False
        count += 1
        raw_exact |= clean_text(row.raw_text) == row.normalized_text
        vote_groups[row.normalized_text] = (count, row.time_seconds, raw_exact)
        if not first_two_vote and count >= 2 and raw_exact:
            first_two_vote = row.normalized_text
    candidates = aggregator.candidates()
    return {
        "first_valid": valid[0].normalized_text,
        "best_quality": max(valid, key=lambda row: row.quality_score).normalized_text,
        "best_evidence": max(valid, key=lambda row: row.weight).normalized_text,
        "temporal_rank": candidates[0].plate,
        "two_vote": first_two_vote,
    }


def quality_scores(video_path: Path, rows: list[dict[str, str]]) -> dict[int, float]:
    """Decode each needed source frame once; quality is calculated on YOLO crops."""
    frame_to_rows: dict[int, list[tuple[int, dict[str, str]]]] = {}
    for index, row in enumerate(rows):
        frame_to_rows.setdefault(int(row["frame"]), []).append((index, row))
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    scores: dict[int, float] = {}
    try:
        for frame_index in sorted(frame_to_rows):
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            ok, frame = capture.read()
            if not ok:
                raise RuntimeError(f"Cannot decode frame {frame_index}")
            height, width = frame.shape[:2]
            for index, row in frame_to_rows[frame_index]:
                x1, y1 = max(0, int(row["x1"])), max(0, int(row["y1"]))
                x2, y2 = min(width, int(row["x2"])), min(height, int(row["y2"]))
                crop = frame[y1:y2, x1:x2]
                scores[index] = plate_crop_quality(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)) if crop.size else 0.0
    finally:
        capture.release()
    return scores


def evaluate(
    passages: list[dict[str, str]],
    detections: list[dict[str, str]],
    readings: list[dict[str, str]],
    scores: dict[int, float],
) -> tuple[dict[str, object], list[dict[str, object]]]:
    if len(detections) != len(readings):
        raise ValueError("Detections and OCR readings must have the same row count")
    for detection, reading in zip(detections, readings, strict=True):
        if detection["frame"] != reading["frame"]:
            raise ValueError("Detections and OCR readings are not aligned")
    results: list[dict[str, object]] = []
    confirmed = [p for p in passages if p["status"] == "confirmed"]
    for passage in confirmed:
        expected = passage["expected"]
        if not is_valid_plate(expected):
            raise ValueError(f"Invalid reference plate: {passage['passage_id']}")
        # Indices are assigned to the full aligned CSV so scores cannot drift.
        frames = set(passage["frames"].split("|"))
        x_min = int(passage.get("x_min") or 0)
        x_max = int(passage.get("x_max") or 10**9)
        indices = [i for i, d in enumerate(detections)
                   if d["frame"] in frames and x_min <= int(d["x1"]) < x_max]
        plate_rows = [PlateReading(
            raw_text=readings[i]["raw_text"],
            normalized_text=readings[i]["normalized_text"],
            detector_confidence=float(readings[i]["detector_confidence"]),
            ocr_confidence=float(readings[i]["ocr_confidence"]),
            quality_score=scores.get(i, 0.0),
            frame_index=int(readings[i]["frame"]),
            time_seconds=float(readings[i]["time_seconds"]),
        ) for i in indices]
        choices = select_readings(plate_rows)
        valid = [row for row in plate_rows if is_valid_plate(row.normalized_text)]
        results.append({
            "passage_id": passage["passage_id"],
            "expected": expected,
            "detections": len(plate_rows),
            "valid_readings": len(valid),
            "oracle_any_exact": any(row.normalized_text == expected for row in valid),
            **{name: value for name, value in choices.items()},
            **{f"{name}_exact": value == expected for name, value in choices.items()},
        })
    methods = ("first_valid", "best_quality", "best_evidence", "temporal_rank", "two_vote")
    summary: dict[str, object] = {
        "confirmed_passages": len(results),
        "passages_with_multiple_valid_readings": sum(int(r["valid_readings"]) > 1 for r in results),
        "oracle_any_exact": sum(bool(r["oracle_any_exact"]) for r in results),
        "exact_by_method": {method: sum(bool(r[f"{method}_exact"]) for r in results) for method in methods},
        "two_vote_decisions": sum(bool(r["two_vote"]) for r in results),
        "decisions_changed_from_first_valid": {
            method: sum(r[method] != r["first_valid"] for r in results)
            for method in methods if method != "first_valid"
        },
        "scope": "exploratory, manually selected passages; offline selection after observing each passage",
    }
    return summary, results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--passages", type=Path, required=True)
    parser.add_argument("--detections", type=Path, required=True)
    parser.add_argument("--readings", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    passages, detections, readings = map(read_csv, (args.passages, args.detections, args.readings))
    if len(detections) != len(readings):
        raise ValueError("Detections and OCR readings must have the same row count")
    scored = [
        {"frame": d["frame"], "x1": d["x1"], "y1": d["y1"], "x2": d["x2"], "y2": d["y2"]}
        for d in detections
    ]
    summary, results = evaluate(passages, detections, readings, quality_scores(args.video, scored))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "temporal-selection-summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    with (args.output_dir / "temporal-selection-passages.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0]) if results else [])
        writer.writeheader()
        writer.writerows(results)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
