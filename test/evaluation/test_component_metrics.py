
import unittest

from test.evaluation.component_metrics import compute_component_metrics


class TestComponentMetrics(unittest.TestCase):

    def setUp(self):
        self.annotations = {
            "cases": {
                "16": {
                    "components": [
                        {"status": "supported"},
                        {"status": "supported"},
                        {"status": "supported"},
                        {"status": "unsupported"},
                        {"status": "unsupported"},
                        {"status": "unsupported"},
                        {"status": "unsupported"},
                    ]
                }
            }
        }

    def test_total_components(self):
        metrics = compute_component_metrics(self.annotations)
        self.assertEqual(metrics["total_components"], 7)

    def test_supported_components(self):
        metrics = compute_component_metrics(self.annotations)
        self.assertEqual(metrics["supported_components"], 3)

    def test_unsupported_components(self):
        metrics = compute_component_metrics(self.annotations)
        self.assertEqual(metrics["unsupported_components"], 4)

    def test_micro_coverage(self):
        metrics = compute_component_metrics(self.annotations)
        self.assertAlmostEqual(metrics["micro_coverage"], 3 / 7)

    def test_macro_coverage(self):
        metrics = compute_component_metrics(self.annotations)
        self.assertAlmostEqual(metrics["macro_coverage"], 3 / 7)

    def test_empty_annotations(self):
        with self.assertRaises(ValueError):
            compute_component_metrics({"cases": {}})

    def test_invalid_component_status(self):
        annotations = {
            "cases": {
                "1": {
                    "components": [
                        {"status": "unknown"}
                    ]
                }
            }
        }

        with self.assertRaises(ValueError):
            compute_component_metrics(annotations)


if __name__ == "__main__":
    unittest.main()
