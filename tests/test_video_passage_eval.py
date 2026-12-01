import unittest

from scripts.evaluate_video_passages import evaluate_passages


class VideoPassageEvaluationTest(unittest.TestCase):
    def test_separates_two_vehicles_in_one_frame_and_counts_a_miss(self):
        passages = [
            {"passage_id": "A", "frames": "10", "expected": "ABC1D23",
             "status": "confirmed", "x_min": "0", "x_max": "500"},
            {"passage_id": "B", "frames": "10", "expected": "DEF4G56",
             "status": "confirmed", "x_min": "500", "x_max": "1000"},
            {"passage_id": "C", "frames": "20", "expected": "JKL1234",
             "status": "confirmed"},
            {"passage_id": "D", "frames": "30", "expected": "",
             "status": "illegible"},
        ]
        detections = [
            {"frame": "10", "x1": "100"},
            {"frame": "10", "x1": "700"},
            {"frame": "30", "x1": "200"},
        ]
        readings = [
            {"frame": "10", "normalized_text": "ABC1D23", "valid_plate": "True"},
            {"frame": "10", "normalized_text": "DEF4G56", "valid_plate": "True"},
            {"frame": "30", "normalized_text": "", "valid_plate": "False"},
        ]

        summary = evaluate_passages(passages, detections, readings)

        self.assertEqual(summary["passages_reviewed"], 4)
        self.assertEqual(summary["passages_with_detection"], 3)
        self.assertEqual(summary["confirmed_passages_with_exact_reading"], 2)
        self.assertEqual(summary["valid_format_rows_in_confirmed_passages"], 2)

    def test_rejects_misaligned_ocr_rows(self):
        passages = [{"passage_id": "A", "frames": "10", "expected": "ABC1D23",
                     "status": "confirmed"}]
        with self.assertRaises(ValueError):
            evaluate_passages(passages, [{"frame": "10", "x1": "0"}],
                              [{"frame": "11", "normalized_text": "ABC1D23",
                                "valid_plate": "True"}])


if __name__ == "__main__":
    unittest.main()
