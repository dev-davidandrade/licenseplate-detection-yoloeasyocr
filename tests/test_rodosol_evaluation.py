import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.evaluate_rodosol import iou, load_entries, read_annotation, recognize_two_line


class RodoSolEvaluationTests(unittest.TestCase):
    def test_two_line_mode_assembles_top_and_bottom_without_reference_label(self):
        class Reader:
            def __init__(self):
                self.calls = 0

            def recognize(self, crop, **kwargs):
                self.calls += 1
                return [(None, "ABC" if self.calls == 1 else "1D23", 0.8)]

        class Recognizer:
            reader = Reader()

        raw, normalized, confidence = recognize_two_line(
            Recognizer(), np.zeros((100, 100, 3), dtype=np.uint8)
        )
        self.assertEqual((raw, normalized), ("ABC1D23", "ABC1D23"))
        self.assertAlmostEqual(confidence, 0.8)

    def test_split_sampling_is_reproducible_and_balanced(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            lines = []
            for group in ("cars-br", "cars-me", "motorcycles-br", "motorcycles-me"):
                for index in range(5):
                    lines.append(f"./images/{group}/{index}.jpg;validation")
            (root / "split.txt").write_text("\n".join(lines), encoding="utf-8")
            first = load_entries(root, "validation", 2, 42)
            self.assertEqual(first, load_entries(root, "validation", 2, 42))
            self.assertEqual(len(first), 8)
            self.assertEqual({group: sum(name == group for name, _ in first)
                              for group in {name for name, _ in first}},
                             {group: 2 for group in ("cars-br", "cars-me", "motorcycles-br", "motorcycles-me")})

    def test_annotation_bounding_box_and_overlap(self):
        with tempfile.TemporaryDirectory() as temporary:
            image = Path(temporary) / "image.jpg"
            image.with_suffix(".txt").write_text(
                "plate: ABC1D23\ncorners: 10,20 30,20 30,30 10,30\n",
                encoding="utf-8",
            )
            plate, box = read_annotation(image, 100, 100)
            self.assertEqual(plate, "ABC1D23")
            self.assertEqual(box, (10, 20, 31, 31))
            self.assertEqual(iou(box, box), 1.0)
            self.assertEqual(iou(box, (40, 40, 50, 50)), 0.0)


if __name__ == "__main__":
    unittest.main()
