
import json
from pathlib import Path
from collections import Counter, defaultdict

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EVALUATION_DIR = PROJECT_ROOT / "test" / "evaluation"

INPUT_PATH = EVALUATION_DIR / "ese_relevance_annotations.json"
OUTPUT_PATH = EVALUATION_DIR / "ese_relevance_evaluation_results.json"

NLI_THRESHOLD = 0.70

VALID_LABELS = {
    "relevant",
    "partially_relevant",
    "irrelevant",
    "unknown"
}


def load_annotations():
    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Annotation file not found: {INPUT_PATH}"
        )

    with INPUT_PATH.open("r", encoding="utf-8") as file:
        data = json.load(file)

    annotations = data.get("annotations")

    if not isinstance(annotations, list):
        raise ValueError("'annotations' must be a list.")

    return data, annotations


def calculate_binary_metrics(tp, tn, fp, fn):
    total = tp + tn + fp + fn

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )

    accuracy = (tp + tn) / total if total else 0.0
    balanced_accuracy = (
        (recall + specificity) / 2
        if total
        else 0.0
    )

    return {
        "total": total,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "specificity": round(specificity, 4),
        "f1": round(f1, 4),
        "balanced_accuracy": round(balanced_accuracy, 4)
    }


def evaluate_method(records):
    label_counts = Counter(
        record.get("relevance_label")
        for record in records
    )

    completed = sum(
        label_counts[label]
        for label in VALID_LABELS
    )

    unknown_count = label_counts["unknown"]

    judged_count = (
        label_counts["relevant"]
        + label_counts["partially_relevant"]
        + label_counts["irrelevant"]
    )

    relevance_rate = (
        label_counts["relevant"] / judged_count
        if judged_count
        else None
    )

    partial_rate = (
        label_counts["partially_relevant"] / judged_count
        if judged_count
        else None
    )

    irrelevant_rate = (
        label_counts["irrelevant"] / judged_count
        if judged_count
        else None
    )

    tp = tn = fp = fn = 0
    nli_evaluated = 0
    missing_nli_scores = 0

    for record in records:
        label = record.get("relevance_label")

        # Binary NLI evaluation excludes partial and unknown labels.
        if label not in {"relevant", "irrelevant"}:
            continue

        scores = record.get(
            "nli_scores_for_later_comparison", {}
        )

        entailment = scores.get("entailment")

        if entailment is None:
            missing_nli_scores += 1
            continue

        try:
            entailment = float(entailment)
        except (TypeError, ValueError):
            missing_nli_scores += 1
            continue

        predicted_relevant = entailment >= NLI_THRESHOLD
        actual_relevant = label == "relevant"

        nli_evaluated += 1

        if actual_relevant and predicted_relevant:
            tp += 1
        elif not actual_relevant and not predicted_relevant:
            tn += 1
        elif not actual_relevant and predicted_relevant:
            fp += 1
        else:
            fn += 1

    return {
        "candidate_count": len(records),
        "completed_annotations": completed,
        "incomplete_annotations": len(records) - completed,
        "relevance_distribution": {
            label: label_counts[label]
            for label in sorted(VALID_LABELS)
        },
        "relevance_rates": {
            "relevant_rate": (
                round(relevance_rate, 4)
                if relevance_rate is not None else None
            ),
            "partially_relevant_rate": (
                round(partial_rate, 4)
                if partial_rate is not None else None
            ),
            "irrelevant_rate": (
                round(irrelevant_rate, 4)
                if irrelevant_rate is not None else None
            ),
            "unknown_count": unknown_count
        },
        "nli_vs_manual_relevance": {
            "threshold": NLI_THRESHOLD,
            "evaluated_candidates": nli_evaluated,
            "missing_nli_scores": missing_nli_scores,
            "excluded_partial_and_unknown": (
                label_counts["partially_relevant"] + unknown_count
            ),
            "metrics": calculate_binary_metrics(
                tp, tn, fp, fn
            )
        }
    }


def main():
    data, annotations = load_annotations()

    print("=" * 80)
    print("ESE RETRIEVAL RELEVANCE EVALUATION")
    print("=" * 80)

    if not annotations:
        raise ValueError("No annotation records found.")

    annotation_ids = [
        item.get("annotation_id")
        for item in annotations
    ]

    duplicate_ids = [
        annotation_id
        for annotation_id, count in Counter(annotation_ids).items()
        if count > 1
    ]

    if duplicate_ids:
        raise ValueError(
            f"Duplicate annotation IDs found: {duplicate_ids[:10]}"
        )

    invalid_labels = []
    for record in annotations:
        label = record.get("relevance_label")

        if label is not None and label not in VALID_LABELS:
            invalid_labels.append({
                "annotation_id": record.get("annotation_id"),
                "label": label
            })

    if invalid_labels:
        raise ValueError(
            f"Invalid relevance labels found: {invalid_labels[:10]}"
        )

    methods = defaultdict(list)

    for record in annotations:
        methods[record.get("method", "unknown")].append(record)

    total_completed = sum(
        record.get("relevance_label") in VALID_LABELS
        for record in annotations
    )

    total_candidates = len(annotations)

    print(f"Total candidates: {total_candidates}")
    print(f"Completed annotations: {total_completed}")
    print(f"Remaining annotations: {total_candidates - total_completed}")

    if total_completed < total_candidates:
        print("\nAnnotation is incomplete.")
        print("Complete all relevance labels before final evaluation.")
        print("\nCurrent progress by method:")

        for method in sorted(methods):
            records = methods[method]
            completed = sum(
                record.get("relevance_label") in VALID_LABELS
                for record in records
            )

            print(
                f"{method}: {completed}/{len(records)} completed"
            )

        return

    method_results = {}

    print("\n" + "-" * 80)
    print("METHOD-WISE RESULTS")
    print("-" * 80)

    for method in sorted(methods):
        result = evaluate_method(methods[method])
        method_results[method] = result

        distribution = result["relevance_distribution"]
        nli_metrics = result["nli_vs_manual_relevance"]["metrics"]

        print(f"\nMETHOD: {method}")
        print(f"Candidates: {result['candidate_count']}")
        print(f"Relevant: {distribution['relevant']}")
        print(f"Partially relevant: {distribution['partially_relevant']}")
        print(f"Irrelevant: {distribution['irrelevant']}")
        print(f"Unknown: {distribution['unknown']}")

        print(
            "Manual relevance rate:",
            result["relevance_rates"]["relevant_rate"]
        )

        print(
            "NLI binary F1:",
            nli_metrics["f1"]
        )

        print(
            "NLI balanced accuracy:",
            nli_metrics["balanced_accuracy"]
        )

    output = {
        "experiment": "ese_retrieval_relevance_evaluation",
        "version": "1.0",
        "source_file": INPUT_PATH.name,
        "nli_threshold": NLI_THRESHOLD,
        "total_candidates": total_candidates,
        "completed_annotations": total_completed,
        "method_results": method_results,
        "methodology": {
            "relevance_rate": (
                "Relevant candidates divided by all judged candidates. "
                "Partially relevant candidates remain in the denominator."
            ),
            "nli_binary_evaluation": (
                "Relevant is positive and irrelevant is negative. "
                "Partially relevant and unknown candidates are excluded."
            ),
            "nli_prediction_rule": (
                "Entailment score >= threshold predicts relevant."
            ),
            "warning": (
                "Results are based on manually annotated candidates from "
                "the same 28 propositions. They are exploratory and do "
                "not establish general performance."
            )
        }
    }

    OUTPUT_PATH.write_text(
        json.dumps(output, indent=4, ensure_ascii=False),
        encoding="utf-8"
    )

    print("\n" + "=" * 80)
    print("EVALUATION COMPLETED")
    print("=" * 80)
    print(f"Results saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
