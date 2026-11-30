"""Compare PaddleOCR text recognition on annotated RodoSol validation crops.

This is an optional experiment. It does not change the application's OCR.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import cv2

from backend.services.plate_utils import clean_text, normalize_plate_text
from scripts.evaluate_rodosol import GROUPS, load_entries, read_annotation


def line_crops(crop):
    height, width = crop.shape[:2]
    left, right = int(width * 0.05), max(int(width * 0.05) + 1, int(width * 0.95))
    if width / height <= 1.7:
        return (
            crop[int(height * 0.18):int(height * 0.58), left:right],
            crop[int(height * 0.50):int(height * 0.95), left:right],
        )
    return (crop[int(height * 0.25):max(int(height * 0.25) + 1, int(height * 0.95)), left:right],)


def read_lines(model, crops):
    texts = []
    scores = []
    for crop in crops:
        if crop.size == 0:
            return "", 0.0
        result = list(model.predict(input=crop, batch_size=1))
        if not result:
            return "", 0.0
        payload = result[0].json["res"]
        texts.append(clean_text(payload["rec_text"]))
        scores.append(float(payload["rec_score"]))
    return "".join(texts), min(scores)


def load_detector_boxes(path: Path):
    with path.open(encoding="utf-8", newline="") as file:
        return {row["image"]: json.loads(row["detected_box"])
                for row in csv.DictReader(file)
                if row["crop_source"] == "detector" and row["matched"] == "True"
                and row["detected_box"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("dataset/tbFcZE-RodoSol-ALPR"))
    parser.add_argument("--per-group", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model-name", default="PP-OCRv5_mobile_rec")
    parser.add_argument("--detector-details", type=Path,
                        help="YOLO details.csv with detected_box; absent means annotated crops")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/paddleocr-validation"))
    args = parser.parse_args()
    if args.per_group <= 0:
        parser.error("--per-group must be positive; tune OCR on validation only")

    try:
        from paddleocr import TextRecognition
    except ImportError as exc:
        parser.error(f"PaddleOCR is not installed: {exc}")
    model = TextRecognition(model_name=args.model_name, device="cpu")
    detector_boxes = load_detector_boxes(args.detector_details) if args.detector_details else None
    rows = []
    for group, path in load_entries(args.dataset, "validation", args.per_group, args.seed):
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Cannot read image: {path}")
        expected, (x1, y1, x2, y2) = read_annotation(path, image.shape[1], image.shape[0])
        box = detector_boxes.get(str(path)) if detector_boxes is not None else (x1, y1, x2, y2)
        raw, confidence, seconds = "", 0.0, 0.0
        if box is not None:
            x1, y1, x2, y2 = map(int, box)
            started = time.perf_counter()
            raw, confidence = read_lines(model, line_crops(image[y1:y2, x1:x2]))
            seconds = time.perf_counter() - started
        normalized = normalize_plate_text(raw)
        rows.append({"group": group, "image": str(path), "expected": expected,
                     "crop_source": "detector" if detector_boxes is not None else "annotation",
                     "raw_text": raw, "normalized_text": normalized,
                     "confidence": round(confidence, 6), "seconds": round(seconds, 6),
                     "exact": normalized == expected})

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "details.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    summary = {group: {"images": len(group_rows), "exact": sum(row["exact"] for row in group_rows),
                       "mean_seconds": round(sum(row["seconds"] for row in group_rows) / len(group_rows), 6)}
               for group in (*GROUPS, "all")
               if (group_rows := [row for row in rows if group == "all" or row["group"] == group])}
    summary["model_name"] = args.model_name
    summary["crop_source"] = "detector" if detector_boxes is not None else "annotation"
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
