import tempfile
import unittest
from pathlib import Path

from PIL import Image

from scripts.prepare_rodosol_yolo import prepare


class PrepareRodoSolYoloTests(unittest.TestCase):
    def test_preserves_official_splits_and_normalizes_corners(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            lines = []
            for group in ("cars-br", "motorcycles-me"):
                for split in ("training", "validation", "testing"):
                    image = root / "images" / group / f"{split}.jpg"
                    image.parent.mkdir(parents=True, exist_ok=True)
                    Image.new("RGB", (100, 50)).save(image)
                    image.with_suffix(".txt").write_text(
                        "plate: ABC1234\ncorners: 10,10 30,10 30,20 10,20\n",
                        encoding="utf-8",
                    )
                    lines.append(f"./images/{group}/{split}.jpg;{split}")
            (root / "split.txt").write_text("\n".join(lines), encoding="utf-8")

            self.assertEqual(prepare(root), {"train": 2, "val": 2, "test": 2})
            label = (root / "labels/cars-br/training.txt").read_text(encoding="utf-8")
            self.assertEqual(label.split()[0], "0")
            self.assertEqual([float(value) for value in label.split()[1:]],
                             [0.205, 0.31, 0.21, 0.22])
            self.assertIn("images/cars-br/training.jpg", (root / "train.txt").read_text())
            self.assertEqual(prepare(root, cars_only=True),
                             {"train": 1, "val": 1, "test": 1})


if __name__ == "__main__":
    unittest.main()
