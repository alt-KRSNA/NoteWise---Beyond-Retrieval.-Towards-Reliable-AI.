
import json
from pathlib import Path
from collections import Counter

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EVALUATION_DIR = PROJECT_ROOT / "test" / "evaluation"

INPUT_PATH = EVALUATION_DIR / "ese_sentence_level_results.json"
OUTPUT_PATH = EVALUATION_DIR / "ese_error_analysis_results.json"


def load_results():
    if not INPUT_PATH.exists():
        raise FileNotFoundError(f"Input file not found: {INPUT_PATH}")

    with INPUT_PATH.open("r", encoding="utf-8") as file:
        return json.load(file)


def extract_prediction(case_id, question, proposition_data, method, result):
    """Extract one prediction and its best evidence."""

    if not isinstance(result, dict):
        return None

    expected = proposition_data.get("expected_supported")
    predicted = result.get("predicted_supported")

    if not isinstance(expected, bool) or not isinstance(predicted, bool):
        return None

    evidence = result.get("best_evidence") or {}
    scores = evidence.get("scores") or {}

    return {
        "case_id": case_id,
        "question": question,
        "proposition": proposition_data.get("proposition", ""),
        "method": method,
        "expected_supported": expected,
        "predicted_supported": predicted,
        "prediction_status": result.get("predicted_status"),
        "entailment_score": scores.get("entailment"),
        "contradiction_score": scores.get("contradiction"),
        "neutral_score": scores.get("neutral"),
        "chunk_id": evidence.get("chunk_id"),
        "page_number": evidence.get("page_number"),
        "window_size": evidence.get("window_size"),
        "sentence_start": evidence.get("sentence_start"),
        "sentence_end": evidence.get("sentence_end"),
        "best_evidence": evidence.get("text", "")
    }


def collect_predictions(data):
    """Read sentence-level and window-level predictions."""

    predictions = []

    cases = data.get("cases", [])

    if not isinstance(cases, list):
        raise ValueError("'cases' must be a list.")

    for case in cases:
        case_id = str(case.get("case_id", "unknown"))
        question = case.get("question", "")

        for proposition in case.get("propositions", []):
            sentence_result = proposition.get("sentence_level")

            prediction = extract_prediction(
                case_id,
                question,
                proposition,
                "sentence_level",
                sentence_result
            )

            if prediction is not None:
                predictions.append(prediction)

            window_results = proposition.get("window_results", {})

            for window_size, result in window_results.items():
                prediction = extract_prediction(
                    case_id,
                    question,
                    proposition,
                    f"window_{window_size}",
                    result
                )

                if prediction is not None:
                    predictions.append(prediction)

    return predictions


def calculate_metrics(predictions):
    tp = tn = fp = fn = 0

    for item in predictions:
        expected = item["expected_supported"]
        predicted = item["predicted_supported"]

        if expected and predicted:
            tp += 1
        elif not expected and not predicted:
            tn += 1
        elif not expected and predicted:
            fp += 1
        else:
            fn += 1

    total = len(predictions)

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    specificity = tn / (tn + fp) if tn + fp else 0
    accuracy = (tp + tn) / total if total else 0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    return {
        "total": total,
        "true_positive": tp,
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn,
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "specificity": round(specificity, 4),
        "f1_score": round(f1, 4)
    }


def analyze_method(predictions):
    false_positives = [
        item for item in predictions
        if not item["expected_supported"]
        and item["predicted_supported"]
    ]

    false_negatives = [
        item for item in predictions
        if item["expected_supported"]
        and not item["predicted_supported"]
    ]

    return {
        "metrics": calculate_metrics(predictions),
        "false_positive_cases": false_positives,
        "false_negative_cases": false_negatives
    }


def main():
    data = load_results()
    predictions = collect_predictions(data)

    if not predictions:
        raise ValueError(
            "No valid predictions found. Check the evaluation JSON structure."
        )

    methods = sorted(set(item["method"] for item in predictions))

    report = {
        "experiment": "ese_sentence_level_error_analysis",
        "source_file": INPUT_PATH.name,
        "total_cases": data.get("evaluation_cases"),
        "total_propositions": data.get("total_propositions"),
        "methods": {}
    }

    print("=" * 90)
    print("ESE SENTENCE-LEVEL ERROR ANALYSIS")
    print("=" * 90)

    for method in methods:
        method_predictions = [
            item for item in predictions
            if item["method"] == method
        ]

        analysis = analyze_method(method_predictions)
        report["methods"][method] = analysis

        metrics = analysis["metrics"]

        print(f"\nMETHOD: {method.upper()}")
        print("-" * 60)

        for key, value in metrics.items():
            print(f"{key.replace('_', ' ').title()}: {value}")

        print("\nFALSE POSITIVES")
        for item in analysis["false_positive_cases"]:
            print(f"\nCase: {item['case_id']}")
            print(f"Proposition: {item['proposition']}")
            print(f"Entailment: {item['entailment_score']}")
            print(f"Evidence: {item['best_evidence']}")

        print("\nFALSE NEGATIVES")
        for item in analysis["false_negative_cases"]:
            print(f"\nCase: {item['case_id']}")
            print(f"Proposition: {item['proposition']}")
            print(f"Entailment: {item['entailment_score']}")
            print(f"Evidence: {item['best_evidence']}")

    OUTPUT_PATH.write_text(
        json.dumps(report, indent=4, ensure_ascii=False),
        encoding="utf-8"
    )

    print("\n" + "=" * 90)
    print(f"Total extracted predictions: {len(predictions)}")
    print(f"Methods analyzed: {len(methods)}")
    print(f"Report saved: {OUTPUT_PATH}")
    print("=" * 90)


if __name__ == "__main__":
    main()
