
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EVALUATION_DIR = Path(__file__).resolve().parent

sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(EVALUATION_DIR))

from ese_sentence_level import (
    calculate_metrics,
    extract_annotation_cases,
    generate_passages,
    get_prediction,
    split_sentences,
)


class TestAnnotationLoading(unittest.TestCase):

    def test_dictionary_case_format(self):
        annotations = {
            "cases": {
                "1": {"question": "Question one", "propositions": []},
                "2": {"question": "Question two", "propositions": []},
            }
        }

        cases = extract_annotation_cases(annotations)

        self.assertEqual(len(cases), 2)
        self.assertEqual(cases[0]["case_id"], "1")
        self.assertEqual(cases[1]["case_id"], "2")

    def test_list_case_format(self):
        annotations = {
            "cases": [
                {"case_id": "1", "propositions": []}
            ]
        }

        cases = extract_annotation_cases(annotations)

        self.assertEqual(len(cases), 1)
        self.assertEqual(cases[0]["case_id"], "1")

    def test_invalid_case_format(self):
        with self.assertRaises(ValueError):
            extract_annotation_cases({"cases": "invalid"})


class TestSentenceProcessing(unittest.TestCase):

    def test_sentence_splitting(self):
        text = (
            "Machine learning identifies patterns in data. "
            "It uses these patterns to make predictions."
        )

        sentences = split_sentences(text)

        self.assertEqual(len(sentences), 2)

    def test_generate_sentence_windows(self):
        sentences = [
            "Machine learning identifies patterns.",
            "It learns from training data.",
            "It can make predictions.",
        ]

        passages = generate_passages(sentences)

        one_sentence = [
            item for item in passages
            if item["window_size"] == 1
        ]

        two_sentence = [
            item for item in passages
            if item["window_size"] == 2
        ]

        three_sentence = [
            item for item in passages
            if item["window_size"] == 3
        ]

        self.assertEqual(len(one_sentence), 3)
        self.assertEqual(len(two_sentence), 2)
        self.assertEqual(len(three_sentence), 1)

    def test_empty_sentence_list(self):
        self.assertEqual(generate_passages([]), [])


class TestNLIClassification(unittest.TestCase):

    def test_supported_prediction(self):
        scores = {
            "entailment": 0.95,
            "contradiction": 0.02,
            "neutral": 0.03,
        }

        self.assertEqual(get_prediction(scores), "supported")

    def test_contradicted_prediction(self):
        scores = {
            "entailment": 0.02,
            "contradiction": 0.95,
            "neutral": 0.03,
        }

        self.assertEqual(get_prediction(scores), "contradicted")

    def test_not_supported_prediction(self):
        scores = {
            "entailment": 0.20,
            "contradiction": 0.10,
            "neutral": 0.70,
        }

        self.assertEqual(get_prediction(scores), "not_supported")


class TestEvaluationMetrics(unittest.TestCase):

    def test_metric_calculation(self):
        items = [
            {"expected_supported": True, "predicted_supported": True},
            {"expected_supported": True, "predicted_supported": False},
            {"expected_supported": False, "predicted_supported": True},
            {"expected_supported": False, "predicted_supported": False},
        ]

        metrics = calculate_metrics(items)

        self.assertEqual(metrics["true_positive"], 1)
        self.assertEqual(metrics["true_negative"], 1)
        self.assertEqual(metrics["false_positive"], 1)
        self.assertEqual(metrics["false_negative"], 1)
        self.assertEqual(metrics["accuracy"], 0.5)
        self.assertEqual(metrics["f1_score"], 0.5)

    def test_empty_metrics(self):
        metrics = calculate_metrics([])

        self.assertEqual(metrics["total"], 0)
        self.assertEqual(metrics["accuracy"], 0.0)
        self.assertEqual(metrics["f1_score"], 0.0)


if __name__ == "__main__":
    unittest.main()
