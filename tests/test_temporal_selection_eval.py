import unittest

from backend.services.temporal import PlateReading
from scripts.evaluate_temporal_selection import evaluate, select_readings


class TemporalSelectionEvaluationTest(unittest.TestCase):
    def test_selectors_use_quality_evidence_and_votes_without_reference(self):
        rows = [
            PlateReading("ABC1D24", "ABC1D24", .9, .9, .2, 10),
            PlateReading("ABC1D23", "ABC1D23", .8, .8, .9, 20),
            PlateReading("ABC1D23", "ABC1D23", .8, .8, .8, 30),
        ]
        selected = select_readings(rows)
        self.assertEqual(selected["first_valid"], "ABC1D24")
        self.assertEqual(selected["best_quality"], "ABC1D23")
        self.assertEqual(selected["temporal_rank"], "ABC1D23")
        self.assertEqual(selected["two_vote"], "ABC1D23")

    def test_evaluate_keeps_missing_detection_in_denominator(self):
        passages = [
            {"passage_id": "A", "frames": "10|20", "expected": "ABC1D23", "status": "confirmed"},
            {"passage_id": "B", "frames": "30", "expected": "DEF4G56", "status": "confirmed"},
        ]
        detections = [
            {"frame": "10", "x1": "10"},
            {"frame": "20", "x1": "10"},
        ]
        readings = [
            {"frame": "10", "raw_text": "ABC1D24", "normalized_text": "ABC1D24",
             "detector_confidence": ".9", "ocr_confidence": ".9", "time_seconds": "1"},
            {"frame": "20", "raw_text": "ABC1D23", "normalized_text": "ABC1D23",
             "detector_confidence": ".9", "ocr_confidence": ".9", "time_seconds": "2"},
        ]
        summary, results = evaluate(passages, detections, readings, {0: .2, 1: .9})
        self.assertEqual(summary["confirmed_passages"], 2)
        self.assertEqual(summary["oracle_any_exact"], 1)
        self.assertEqual(summary["exact_by_method"]["first_valid"], 0)
        self.assertEqual(summary["exact_by_method"]["best_quality"], 1)
        self.assertEqual(summary["two_vote_decisions"], 0)
        self.assertEqual(results[1]["detections"], 0)

    def test_two_votes_require_a_short_gap_and_raw_exact_text(self):
        rows = [
            PlateReading("ABC1D23", "ABC1D23", .8, .8, .7, 10, 1.0),
            PlateReading("ABC1D23", "ABC1D23", .8, .8, .7, 60, 6.0),
        ]
        self.assertEqual(select_readings(rows)["two_vote"], "")
        rows.append(PlateReading("ABC1D23", "ABC1D23", .8, .8, .7, 70, 7.0))
        self.assertEqual(select_readings(rows)["two_vote"], "ABC1D23")


if __name__ == "__main__":
    unittest.main()
