"""Run experimental PaddleOCR on detections already exported from a video."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2

from backend.services.plate_utils import is_valid_plate, normalize_plate_text
from scripts.evaluate_paddleocr import line_crops, read_lines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--detections", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/video-paddleocr"))
    parser.add_argument("--model-name", default="PP-OCRv5_mobile_rec")
    args = parser.parse_args()

    from paddleocr import TextRecognition

    model = TextRecognition(model_name=args.model_name, device="cpu")
    capture = cv2.VideoCapture(str(args.video))
    if not capture.isOpened():
        raise FileNotFoundError(args.video)
    with args.detections.open(encoding="utf-8", newline="") as file:
        detections = list(csv.DictReader(file))
    rows = []
    for detection in detections:
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(detection["frame"]))
        okay, frame = capture.read()
        if not okay:
            raise ValueError(f"Cannot read video frame {detection['frame']}")
        x1, y1, x2, y2 = (int(detection[key]) for key in ("x1", "y1", "x2", "y2"))
        raw, confidence = read_lines(model, line_crops(frame[y1:y2, x1:x2]))
        normalized = normalize_plate_text(raw)
        rows.append({"frame": detection["frame"], "time_seconds": detection["time_seconds"],
                     "box": json.dumps([x1, y1, x2, y2]), "detector_confidence": detection["detector_confidence"],
                     "raw_text": raw, "normalized_text": normalized,
                     "ocr_confidence": round(confidence, 6), "valid_plate": is_valid_plate(normalized)})
    capture.release()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    columns = ("frame", "time_seconds", "box", "detector_confidence", "raw_text",
               "normalized_text", "ocr_confidence", "valid_plate")
    with (args.output_dir / "readings.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    summary = {"detections": len(rows), "nonempty_text": sum(bool(row["raw_text"]) for row in rows),
               "valid_format": sum(row["valid_plate"] for row in rows),
               "model_name": args.model_name}
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
