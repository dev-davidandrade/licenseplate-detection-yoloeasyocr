import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scripts.evaluate_paddleocr import line_crops, load_detector_boxes, read_lines


class FakeResult:
    def __init__(self, text, score):
        self.json = {"res": {"rec_text": text, "rec_score": score}}


class FakeModel:
    def __init__(self):
        self.values = iter((FakeResult("MRJ", 0.9), FakeResult("8C77", 0.8)))

    def predict(self, input, batch_size):
        return [next(self.values)]


class PaddleEvaluationTests(unittest.TestCase):
    def test_motorcycle_uses_two_lines(self):
        crop = np.zeros((100, 100, 3), dtype=np.uint8)
        pieces = line_crops(crop)
        self.assertEqual(len(pieces), 2)
        self.assertEqual([piece.shape[0] for piece in pieces], [39, 45])

    def test_car_uses_one_line(self):
        self.assertEqual(len(line_crops(np.zeros((100, 200, 3), dtype=np.uint8))), 1)

    def test_results_are_joined_in_line_order(self):
        crop = np.zeros((10, 30, 3), dtype=np.uint8)
        self.assertEqual(read_lines(FakeModel(), (crop, crop)), ("MRJ8C77", 0.8))

    def test_only_matched_detector_boxes_are_loaded(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "details.csv"
            path.write_text("image,crop_source,matched,detected_box\n"
                            'a,detector,True,"[1, 2, 3, 4]"\n'
                            'b,detector,False,"[1, 2, 3, 4]"\n', encoding="utf-8")
            self.assertEqual(load_detector_boxes(path), {"a": [1, 2, 3, 4]})


if __name__ == "__main__":
    unittest.main()
