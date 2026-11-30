"""Evaluate annotated RodoSol images with the project's detector and OCR."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
from collections import defaultdict
from pathlib import Path

import cv2

from backend.services.plate_utils import clean_text, normalize_plate_text
from backend.services.recognition import DEFAULT_WEIGHTS, load_default_recognizer


GROUPS = ("cars-br", "cars-me", "motorcycles-br", "motorcycles-me")
SPLITS = ("training", "validation", "testing")
FIELDS = (
    "split", "group", "image", "expected", "ground_truth_box", "detected_box", "detected",
    "matched", "overlap", "detector_confidence", "crop_source", "raw_text",
    "normalized_text", "ocr_confidence", "exact", "normalized_exact",
)


def load_entries(root: Path, split: str, per_group: int | None, seed: int):
    grouped: dict[str, list[Path]] = defaultdict(list)
    for line in (root / "split.txt").read_text(encoding="utf-8").splitlines():
        relative, assigned_split = line.split(";", 1)
        if assigned_split != split:
            continue
        path = root / relative.removeprefix("./")
        group = path.parent.name
        if group not in GROUPS:
            raise ValueError(f"Unknown RodoSol group: {group}")
        grouped[group].append(path)
    rng = random.Random(seed)
    entries = []
    for group in GROUPS:
        paths = sorted(grouped[group])
        if not paths:
            raise ValueError(f"No images for {group} in {split}")
        if per_group is not None:
            paths = sorted(rng.sample(paths, min(per_group, len(paths))))
        entries.extend((group, path) for path in paths)
    return entries


def read_annotation(path: Path, width: int, height: int):
    fields = {}
    for line in path.with_suffix(".txt").read_text(encoding="utf-8").splitlines():
        key, separator, value = line.partition(":")
        if separator:
            fields[key.strip()] = value.strip()
    expected = fields["plate"].upper()
    corners = [tuple(map(int, pair.split(","))) for pair in fields["corners"].split()]
    x1 = max(0, min(x for x, _ in corners))
    y1 = max(0, min(y for _, y in corners))
    x2 = min(width, max(x for x, _ in corners) + 1)
    y2 = min(height, max(y for _, y in corners) + 1)
    if len(corners) != 4 or x2 <= x1 or y2 <= y1:
        raise ValueError(f"Invalid plate annotation: {path}")
    return expected, (x1, y1, x2, y2)


def iou(first, second):
    x1, y1 = max(first[0], second[0]), max(first[1], second[1])
    x2, y2 = min(first[2], second[2]), min(first[3], second[3])
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    first_area = (first[2] - first[0]) * (first[3] - first[1])
    second_area = (second[2] - second[0]) * (second[3] - second[1])
    return intersection / (first_area + second_area - intersection)


def recognize_full(recognizer, crop):
    results = recognizer.reader.recognize(
        crop, allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789",
        decoder="greedy", detail=1,
    )
    if not results:
        return "", "", 0.0
    _, text, confidence = max(results, key=lambda result: float(result[2]))
    raw = clean_text(text)
    return raw, normalize_plate_text(raw), float(confidence)


def recognize_two_line(recognizer, crop):
    height, width = crop.shape[:2]
    if width / height > 1.7:
        return recognizer.recognize_crop(crop)
    left, right = int(width * 0.05), max(int(width * 0.05) + 1, int(width * 0.95))
    pieces = (
        crop[int(height * 0.18):int(height * 0.58), left:right],
        crop[int(height * 0.50):int(height * 0.95), left:right],
    )
    readings = [recognize_full(recognizer, piece) for piece in pieces]
    raw = "".join(item[0] for item in readings)
    confidence = math.prod(item[2] for item in readings) ** 0.5
    return raw, normalize_plate_text(raw), confidence


def evaluate(entries, recognizer, split: str, min_iou: float, crop_mode: str):
    rows = []
    for group, image_path in entries:
        image_bgr = cv2.imread(str(image_path))
        if image_bgr is None:
            raise ValueError(f"Cannot read image: {image_path}")
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        expected, truth_box = read_annotation(
            image_path, image_rgb.shape[1], image_rgb.shape[0]
        )
        prediction = recognizer.detector.predict(
            image_rgb, imgsz=recognizer.imgsz, conf=recognizer.confidence,
            verbose=False,
        )[0]
        # Choose the same box the deployed single-plate flow would choose.
        best_box = max(
            prediction.boxes, key=lambda box: float(box.conf[0]), default=None
        )
        overlap = (
            iou(truth_box, tuple(map(int, best_box.xyxy[0])))
            if best_box is not None else 0.0
        )
        base = {
            "split": split, "group": group, "image": str(image_path),
            "expected": expected, "ground_truth_box": json.dumps(truth_box),
            "detected_box": json.dumps(tuple(map(int, best_box.xyxy[0]))) if best_box is not None else "",
            "detected": best_box is not None, "matched": overlap >= min_iou,
            "overlap": round(overlap, 6),
            "detector_confidence": round(float(best_box.conf[0]), 6) if best_box is not None else 0.0,
        }
        crops = [("annotation", truth_box)]
        if overlap >= min_iou:
            x1, y1, x2, y2 = map(int, best_box.xyxy[0])
            crops.append(("detector", (
                max(0, x1), max(0, y1), min(image_rgb.shape[1], x2),
                min(image_rgb.shape[0], y2),
            )))
        else:
            crops.append(("detector", None))
        for source, box in crops:
            raw, normalized, confidence = ("", "", 0.0)
            if box is not None:
                x1, y1, x2, y2 = box
                crop = image_rgb[y1:y2, x1:x2]
                if crop_mode == "full":
                    raw, normalized, confidence = recognize_full(recognizer, crop)
                elif crop_mode == "two_line":
                    raw, normalized, confidence = recognize_two_line(recognizer, crop)
                else:
                    raw, normalized, confidence = recognizer.recognize_crop(crop)
            rows.append({
                **base, "crop_source": source, "raw_text": raw,
                "normalized_text": normalized, "ocr_confidence": round(confidence, 6),
                "exact": raw == expected, "normalized_exact": normalized == expected,
            })
    return rows


def summarize(rows):
    summary = {}
    for source in ("annotation", "detector"):
        for group in (*GROUPS, "all"):
            subset = [row for row in rows if row["crop_source"] == source and (group == "all" or row["group"] == group)]
            if not subset:
                continue
            summary[f"{source}/{group}"] = {
                "images": len(subset),
                "matched": sum(row["matched"] for row in subset),
                "match_rate": round(sum(row["matched"] for row in subset) / len(subset), 6),
                "raw_exact": sum(row["exact"] for row in subset),
                "normalized_exact": sum(row["normalized_exact"] for row in subset),
                "normalized_exact_rate": round(sum(row["normalized_exact"] for row in subset) / len(subset), 6),
            }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("dataset/tbFcZE-RodoSol-ALPR"))
    parser.add_argument("--split", choices=SPLITS, default="validation")
    parser.add_argument("--per-group", type=int, default=10, help="Sample size in each of the four groups; 0 means all images.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-iou", type=float, default=0.5)
    parser.add_argument("--imgsz", type=int, default=1024)
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--crop-mode", choices=("current", "full", "two_line"), default="current")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS,
                        help="Detector checkpoint; defaults to the original project weights")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/rodosol-pilot"))
    args = parser.parse_args()
    if args.per_group < 0 or not 0 < args.min_iou <= 1 or not 0 < args.confidence <= 1 or args.imgsz <= 0:
        parser.error("Invalid sample size, IoU, confidence, or image size")
    entries = load_entries(args.dataset, args.split, args.per_group or None, args.seed)
    if not args.weights.is_file():
        parser.error(f"Weights not found: {args.weights}")
    recognizer = load_default_recognizer()
    if args.weights.resolve() != DEFAULT_WEIGHTS.resolve():
        from ultralytics import YOLO

        recognizer.detector = YOLO(str(args.weights))
    recognizer.imgsz = args.imgsz
    recognizer.confidence = args.confidence
    rows = evaluate(entries, recognizer, args.split, args.min_iou, args.crop_mode)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "details.csv").open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    summary = summarize(rows)
    model_sha256 = hashlib.sha256(args.weights.read_bytes()).hexdigest()
    (args.output_dir / "summary.json").write_text(
        json.dumps({"split": args.split, "seed": args.seed, "per_group": args.per_group,
                    "min_iou": args.min_iou, "crop_mode": args.crop_mode,
                    "imgsz": args.imgsz, "confidence": args.confidence,
                    "weights": str(args.weights),
                    "model_sha256": model_sha256,
                    "results": summary}, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
