"""Convert RodoSol plate corners to one-class YOLO detection labels.

Run after extracting the RodoSol archive in the training environment. The
original images remain in place. Split lists use absolute paths, so regenerate
them when moving the dataset to another machine.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image

from scripts.evaluate_rodosol import GROUPS, SPLITS, read_annotation


SPLIT_NAMES = {"training": "train", "validation": "val", "testing": "test"}


def prepare(root: Path, *, cars_only: bool = False) -> dict[str, int]:
    root = root.resolve()
    split_path = root / "split.txt"
    if not split_path.is_file():
        raise FileNotFoundError(split_path)
    selected_groups = set(GROUPS[:2] if cars_only else GROUPS)
    selected: dict[str, list[Path]] = {name: [] for name in SPLITS}
    for line in split_path.read_text(encoding="utf-8").splitlines():
        relative, split = line.split(";", 1)
        if split not in selected:
            raise ValueError(f"Unknown split: {split}")
        image = root / relative.removeprefix("./")
        if image.parent.name not in selected_groups:
            continue
        if not image.is_file():
            raise FileNotFoundError(image)
        selected[split].append(image)

    if any(not images for images in selected.values()):
        raise ValueError("Every official split needs at least one image")

    labels = root / "labels"
    for split, images in selected.items():
        for image in images:
            with Image.open(image) as opened:
                width, height = opened.size
            _, (x1, y1, x2, y2) = read_annotation(image, width, height)
            target = labels / image.parent.name / f"{image.stem}.txt"
            target.parent.mkdir(parents=True, exist_ok=True)
            center_x = (x1 + x2) / (2 * width)
            center_y = (y1 + y2) / (2 * height)
            box_width = (x2 - x1) / width
            box_height = (y2 - y1) / height
            target.write_text(
                f"0 {center_x:.8f} {center_y:.8f} {box_width:.8f} {box_height:.8f}\n",
                encoding="utf-8",
            )

    for split, images in selected.items():
        (root / f"{SPLIT_NAMES[split]}.txt").write_text(
            "\n".join(str(image.resolve().as_posix()) for image in images) + "\n",
            encoding="utf-8",
        )
    (root / "data.yaml").write_text(
        f"path: '{root.as_posix()}'\n"
        "train: train.txt\nval: val.txt\ntest: test.txt\n"
        "names:\n  0: license_plate\n",
        encoding="utf-8",
    )
    return {SPLIT_NAMES[split]: len(images) for split, images in selected.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("dataset/tbFcZE-RodoSol-ALPR"))
    parser.add_argument("--cars-only", action="store_true")
    args = parser.parse_args()
    print(prepare(args.dataset, cars_only=args.cars_only))


if __name__ == "__main__":
    main()
