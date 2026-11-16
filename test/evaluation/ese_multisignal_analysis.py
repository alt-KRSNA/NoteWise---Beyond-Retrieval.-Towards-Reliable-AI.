
import json
from pathlib import Path
from statistics import mean, pstdev


BASE_DIR = Path(__file__).parent

RESULTS_PATH = BASE_DIR / "evidence_evaluation_results.json"
ANNOTATIONS_PATH = BASE_DIR / "evidence_annotations.json"
OUTPUT_PATH = BASE_DIR / "ese_multisignal_results.json"


def load_json(path):
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def calculate_metrics(actual, predicted):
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


def extract_features(results, annotations):
    """
    Extract retrieval features without using human annotations
    as predictor inputs.

    Human annotations are used only as ground-truth labels.
    """

    cases = results.get("results")

    if not isinstance(cases, list) or not cases:
        raise ValueError("No evaluation cases found.")

    extracted = []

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

        if len(chunks) < 2:
            raise ValueError(
                f"Case {case_id} needs at least two retrieved chunks."
            )

        scores = [
            float(chunk["similarity_score"])
            for chunk in chunks
        ]

        if any(not 0 <= score <= 1 for score in scores):
            raise ValueError(
                f"Invalid similarity score in case {case_id}."
            )

        features = {
            "top1_similarity": scores[0],
            "mean_retrieval_score": mean(scores),
            "top1_last_score_gap": scores[0] - scores[-1],
            "top1_top2_score_gap": scores[0] - scores[1],
            "retrieval_score_std": pstdev(scores),
        }

        extracted.append({
            "case_id": int(case_id),
            "question": case["question"],
            "label": label,
            "actual_positive": label == "direct_support",
            "features": features,
        })

    return extracted


def evaluate_feature(cases, feature_name):
    """
    Find the best exploratory threshold for one feature.

    Both directions are tested:
    - feature >= threshold
    - feature <= threshold

    Threshold selection and evaluation use the same dataset,
    so these results are exploratory, not generalization results.
    """

    values = [
        case["features"][feature_name]
        for case in cases
    ]

    unique_values = sorted(set(values))

    minimum = unique_values[0]
    maximum = unique_values[-1]

    epsilon = max(1e-12, abs(maximum - minimum) * 1e-9)

    thresholds = {
        minimum - epsilon,
        maximum + epsilon,
    }

    for left, right in zip(unique_values, unique_values[1:]):
        thresholds.add((left + right) / 2)

    actual = [
        case["actual_positive"]
        for case in cases
    ]

    candidates = []

    for direction in ["greater_equal", "less_equal"]:
        for threshold in sorted(thresholds):

            predicted = []

            for case in cases:
                value = case["features"][feature_name]

                if direction == "greater_equal":
                    prediction = value >= threshold
                else:
                    prediction = value <= threshold

                predicted.append(prediction)

            metrics = calculate_metrics(actual, predicted)

            candidates.append({
                "feature": feature_name,
                "direction": direction,
                "threshold": threshold,
                **metrics,
            })

    candidates.sort(
        key=lambda item: (
            item["f1"],
            item["balanced_accuracy"],
            item["precision"],
        ),
        reverse=True,
    )

    return candidates[0]


def analyze_category_features(cases):
    grouped = {}

    for case in cases:
        grouped.setdefault(case["label"], []).append(case)

    summary = {}

    for label, group in grouped.items():

        feature_names = group[0]["features"].keys()

        summary[label] = {
            "case_count": len(group),
            "feature_means": {
                feature: mean(
                    case["features"][feature]
                    for case in group
                )
                for feature in feature_names
            },
        }

    return summary


def build_report(cases):

    feature_names = list(cases[0]["features"].keys())

    feature_results = [
        evaluate_feature(cases, feature)
        for feature in feature_names
    ]

    feature_results.sort(
        key=lambda item: (
            item["f1"],
            item["balanced_accuracy"],
        ),
        reverse=True,
    )

    return {
        "experiment": "multi_signal_feature_analysis",
        "dataset_size": len(cases),
        "positive_class": "direct_support",
        "negative_classes": [
            "partial_support",
            "related_only",
            "no_support",
        ],
        "feature_names": feature_names,
        "category_feature_summary": analyze_category_features(cases),
        "feature_threshold_results": feature_results,
        "case_results": cases,
        "warning": (
            "Feature thresholds are selected and evaluated on "
            "the same 16 cases. Results are exploratory and "
            "must not be interpreted as independent performance."
        ),
    }


def print_report(report):

    print("\n" + "=" * 88)
    print("NOTEWISE — ESE MULTI-SIGNAL ANALYSIS")
    print("=" * 88)

    print(f"Evaluation cases: {report['dataset_size']}")

    print("\nFEATURE MEANS BY EVIDENCE CATEGORY")
    print("-" * 88)

    features = report["feature_names"]

    print(f"{'Category':<18}{'Cases':>7}", end="")

    for feature in features:
        print(f"{feature[:14]:>16}", end="")

    print()
    print("-" * 88)

    for label, summary in report["category_feature_summary"].items():

        print(
            f"{label:<18}"
            f"{summary['case_count']:>7}",
            end="",
        )

        for feature in features:
            print(
                f"{summary['feature_means'][feature]:>16.4f}",
                end="",
            )

        print()

    print("\nBEST EXPLORATORY THRESHOLD PER FEATURE")
    print("-" * 88)

    print(
        f"{'Feature':<27}"
        f"{'Direction':<17}"
        f"{'Threshold':>11}"
        f"{'Precision':>11}"
        f"{'Recall':>10}"
        f"{'F1':>10}"
        f"{'Bal. Acc.':>12}"
    )

    print("-" * 88)

    for result in report["feature_threshold_results"]:

        print(
            f"{result['feature']:<27}"
            f"{result['direction']:<17}"
            f"{result['threshold']:>11.4f}"
            f"{result['precision']:>11.4f}"
            f"{result['recall']:>10.4f}"
            f"{result['f1']:>10.4f}"
            f"{result['balanced_accuracy']:>12.4f}"
        )

    print("\nCASE-LEVEL RETRIEVAL FEATURES")
    print("-" * 88)

    for case in report["case_results"]:

        print(
            f"Case {case['case_id']:>2} | "
            f"{case['label']:<16} | "
            f"Top-1: {case['features']['top1_similarity']:.4f} | "
            f"Mean: {case['features']['mean_retrieval_score']:.4f} | "
            f"Top-1/last gap: "
            f"{case['features']['top1_last_score_gap']:.4f}"
        )

    print("=" * 88)


def main():

    results = load_json(RESULTS_PATH)
    annotations = load_json(ANNOTATIONS_PATH)

    cases = extract_features(results, annotations)

    report = build_report(cases)

    print_report(report)

    with OUTPUT_PATH.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print(f"\nResults saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
