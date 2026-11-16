
import json
from pathlib import Path


BASE_DIR = Path(__file__).parent

RESULTS_PATH = BASE_DIR / "evidence_evaluation_results.json"
ANNOTATIONS_PATH = BASE_DIR / "evidence_annotations.json"
OUTPUT_PATH = BASE_DIR / "ese_baseline_results.json"

INITIAL_THRESHOLD = 0.70


def load_json(path):
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def calculate_metrics(actual, predicted):
    """
    Calculate binary classification metrics.

    Positive class: direct_support
    Negative class: everything else.
    """

    tp = sum(a and p for a, p in zip(actual, predicted))
    tn = sum(not a and not p for a, p in zip(actual, predicted))
    fp = sum(not a and p for a, p in zip(actual, predicted))
    fn = sum(a and not p for a, p in zip(actual, predicted))

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )

    specificity = tn / (tn + fp) if tn + fp else 0.0

    balanced_accuracy = (recall + specificity) / 2

    return {
        "true_positive": tp,
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "specificity": specificity,
        "balanced_accuracy": balanced_accuracy,
    }


def evaluate_baseline(results, annotations, threshold):
    """
    Evaluate a top-1 similarity threshold baseline.

    The predictor only uses retrieval similarity.
    Human annotations are used only as evaluation labels.
    """

    cases = results.get("results")

    if not isinstance(cases, list) or not cases:
        raise ValueError("No evaluation cases found.")

    actual = []
    predicted = []
    case_details = []

    for case in cases:

        case_id = str(case["case_id"])

        annotation = annotations.get(case_id)

        if annotation is None:
            raise ValueError(
                f"Missing annotation for case {case_id}."
            )

        label = annotation["label"]

        if label != case["expected_label"]:
            raise ValueError(
                f"Label mismatch for case {case_id}."
            )

        chunks = case.get("retrieved_chunks", [])

        if not chunks:
            raise ValueError(
                f"No retrieved chunks for case {case_id}."
            )

        top1_score = float(chunks[0]["similarity_score"])

        if not 0 <= top1_score <= 1:
            raise ValueError(
                f"Invalid similarity score in case {case_id}."
            )

        # Human annotation: evaluation ground truth.
        actual_label = label == "direct_support"

        # System prediction: retrieval score only.
        predicted_label = top1_score >= threshold

        actual.append(actual_label)
        predicted.append(predicted_label)

        case_details.append({
            "case_id": int(case_id),
            "question": case["question"],
            "actual_label": label,
            "top1_score": top1_score,
            "predicted_label": (
                "direct_support"
                if predicted_label
                else "not_direct_support"
            ),
            "correct": actual_label == predicted_label,
        })

    metrics = calculate_metrics(actual, predicted)

    return {
        "threshold": threshold,
        "total_cases": len(cases),
        "metrics": metrics,
        "cases": case_details,
    }


def evaluate_thresholds(results, annotations):
    """
    Explore alternative thresholds.

    These results are exploratory because the same small
    dataset is used to compare thresholds.
    """

    scores = sorted({
        float(chunk["similarity_score"])
        for case in results["results"]
        for chunk in case["retrieved_chunks"]
    })

    candidates = {0.0, 1.0}

    for score in scores:
        candidates.add(score)

    for left, right in zip(scores, scores[1:]):
        candidates.add((left + right) / 2)

    evaluations = []

    for threshold in sorted(candidates):

        result = evaluate_baseline(
            results,
            annotations,
            threshold,
        )

        evaluations.append({
            "threshold": threshold,
            **result["metrics"],
        })

    evaluations.sort(
        key=lambda item: (
            item["f1"],
            item["balanced_accuracy"],
        ),
        reverse=True,
    )

    return evaluations


def print_report(baseline, threshold_results):

    metrics = baseline["metrics"]

    print("\n" + "=" * 72)
    print("NOTEWISE — EVIDENCE SUFFICIENCY ESTIMATION")
    print("EXPERIMENT 1: TOP-1 SIMILARITY BASELINE")
    print("=" * 72)

    print(f"Evaluation cases: {baseline['total_cases']}")
    print(f"Initial threshold: {baseline['threshold']:.4f}")

    print("\nCLASSIFICATION RESULTS")
    print("-" * 72)

    print(f"True positives:       {metrics['true_positive']}")
    print(f"True negatives:       {metrics['true_negative']}")
    print(f"False positives:      {metrics['false_positive']}")
    print(f"False negatives:      {metrics['false_negative']}")

    print("\nPERFORMANCE METRICS")
    print("-" * 72)

    for name in [
        "precision",
        "recall",
        "f1",
        "specificity",
        "balanced_accuracy",
    ]:
        print(f"{name.replace('_', ' ').title():<23}: {metrics[name]:.4f}")

    print("\nCASE-LEVEL PREDICTIONS")
    print("-" * 72)

    for case in baseline["cases"]:
        print(
            f"Case {case['case_id']:>2} | "
            f"Score: {case['top1_score']:.4f} | "
            f"Actual: {case['actual_label']:<16} | "
            f"Predicted: {case['predicted_label']:<20} | "
            f"{'Correct' if case['correct'] else 'Incorrect'}"
        )

    print("\nTOP 5 EXPLORATORY THRESHOLDS")
    print("-" * 72)

    print(
        f"{'Threshold':<12}"
        f"{'Precision':>12}"
        f"{'Recall':>12}"
        f"{'F1':>12}"
        f"{'Balanced Acc.':>16}"
    )

    for item in threshold_results[:5]:
        print(
            f"{item['threshold']:<12.4f}"
            f"{item['precision']:>12.4f}"
            f"{item['recall']:>12.4f}"
            f"{item['f1']:>12.4f}"
            f"{item['balanced_accuracy']:>16.4f}"
        )

    print("=" * 72)


def main():

    results = load_json(RESULTS_PATH)
    annotations = load_json(ANNOTATIONS_PATH)

    baseline = evaluate_baseline(
        results,
        annotations,
        INITIAL_THRESHOLD,
    )

    threshold_results = evaluate_thresholds(
        results,
        annotations,
    )

    report = {
        "experiment": "top1_similarity_threshold",
        "positive_class": "direct_support",
        "negative_classes": [
            "partial_support",
            "related_only",
            "no_support",
        ],
        "baseline": baseline,
        "exploratory_threshold_analysis": threshold_results,
        "warning": (
            "Threshold comparisons use the same small dataset "
            "for exploration and evaluation. Results do not "
            "represent independent generalization performance."
        ),
    }

    print_report(baseline, threshold_results)

    with OUTPUT_PATH.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print(f"\nResults saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
