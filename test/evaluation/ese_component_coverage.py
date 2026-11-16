
import json
from pathlib import Path

from app.generation.evidence_verifier import predict_nli


BASE_DIR = Path(__file__).parent

RESULTS_PATH = BASE_DIR / "evidence_evaluation_results.json"
ANNOTATIONS_PATH = BASE_DIR / "component_annotations.json"

OUTPUT_PATH = BASE_DIR / "ese_component_coverage_results.json"

NLI_THRESHOLD = 0.70


def load_json(path):
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def calculate_metrics(actual, predicted):
    """Calculate binary component-level classification metrics."""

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

    accuracy = (tp + tn) / len(actual) if actual else 0.0

    return {
        "true_positive": tp,
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def evaluate_component_coverage(results, annotations, threshold):
    """
    Test whether NLI can identify supported question components.

    Human component statuses are used only as ground-truth labels.
    """

    evaluation_cases = results.get("results")
    annotated_cases = annotations.get("cases")

    if not isinstance(evaluation_cases, list) or not evaluation_cases:
        raise ValueError("No evaluation cases found.")

    if not isinstance(annotated_cases, dict):
        raise ValueError("Invalid component annotations.")

    actual = []
    predicted = []
    case_results = []

    for case in evaluation_cases:

        case_id = str(case["case_id"])

        annotation = annotated_cases.get(case_id)

        if annotation is None:
            raise ValueError(
                f"Missing component annotation for case {case_id}."
            )

        # Validate the question when it exists in the annotation.
        # Some existing annotations intentionally omit this metadata.
        annotated_question = annotation.get("question")

        if (
            annotated_question is not None
            and annotated_question != case["question"]
        ):
            raise ValueError(
                f"Question mismatch for case {case_id}."
            )

        chunks = case.get("retrieved_chunks", [])

        if not chunks:
            raise ValueError(
                f"No retrieved chunks for case {case_id}."
            )

        components = annotation.get("components")

        if not isinstance(components, list) or not components:
            raise ValueError(
                f"Missing components for case {case_id}."
            )

        component_results = []

        for component in components:

            component_text = component.get("component")

            if not isinstance(component_text, str) or not component_text.strip():
                raise ValueError(
                    f"Invalid component text in case {case_id}."
                )

            status = component.get("status")

            if status not in {"supported", "unsupported"}:
                raise ValueError(
                    f"Invalid annotation status in case {case_id}: {status}"
                )

            # Human annotation is used only as the target label.
            actual_supported = status == "supported"

            best_entailment_score = None
            best_supporting_rank = None

            # Compare the component against every retrieved chunk.
            for rank, chunk in enumerate(chunks, start=1):

                evidence = chunk.get("text")

                if not isinstance(evidence, str) or not evidence.strip():
                    continue

                label, score = predict_nli(
                    premise=evidence,
                    hypothesis=component_text,
                )

                if (
                    label == "entailment"
                    and (
                        best_entailment_score is None
                        or score > best_entailment_score
                    )
                ):
                    best_entailment_score = score
                    best_supporting_rank = rank

            predicted_supported = (
                best_entailment_score is not None
                and best_entailment_score >= threshold
            )

            actual.append(actual_supported)
            predicted.append(predicted_supported)

            component_results.append({
                "component": component_text,
                "actual_status": (
                    "supported" if actual_supported else "unsupported"
                ),
                "predicted_status": (
                    "supported" if predicted_supported else "unsupported"
                ),
                "best_entailment_score": best_entailment_score,
                "best_supporting_rank": best_supporting_rank,
                "correct": actual_supported == predicted_supported,
            })

        case_results.append({
            "case_id": int(case_id),
            "question": case["question"],
            "components": component_results,
        })

    metrics = calculate_metrics(actual, predicted)

    return {
        "threshold": threshold,
        "total_cases": len(case_results),
        "total_components": len(actual),
        "metrics": metrics,
        "case_results": case_results,
    }


def print_report(report):

    metrics = report["metrics"]

    print("\n" + "=" * 76)
    print("NOTEWISE — ESE SEMANTIC COMPONENT COVERAGE")
    print("=" * 76)

    print(f"Evaluation cases:       {report['total_cases']}")
    print(f"Total components:       {report['total_components']}")
    print(f"NLI threshold:          {report['threshold']:.2f}")

    print("\nCOMPONENT CLASSIFICATION RESULTS")
    print("-" * 76)

    print(f"True positives:         {metrics['true_positive']}")
    print(f"True negatives:         {metrics['true_negative']}")
    print(f"False positives:        {metrics['false_positive']}")
    print(f"False negatives:        {metrics['false_negative']}")

    print("\nPERFORMANCE METRICS")
    print("-" * 76)

    for name in ["accuracy", "precision", "recall", "f1"]:
        print(
            f"{name.replace('_', ' ').title():<23}: "
            f"{metrics[name]:.4f}"
        )

    print("\nCASE-LEVEL COMPONENT RESULTS")
    print("-" * 76)

    for case in report["case_results"]:

        supported = sum(
            item["predicted_status"] == "supported"
            for item in case["components"]
        )

        total = len(case["components"])

        print(
            f"Case {case['case_id']:>2}: "
            f"{supported}/{total} components predicted supported"
        )

        for component in case["components"]:

            score = component["best_entailment_score"]

            score_text = (
                f"{score:.4f}" if score is not None else "None"
            )

            print(
                f"    Actual: {component['actual_status']:<12} "
                f"Predicted: {component['predicted_status']:<12} "
                f"Score: {score_text}"
            )

    print("=" * 76)


def main():

    results = load_json(RESULTS_PATH)
    annotations = load_json(ANNOTATIONS_PATH)

    report = evaluate_component_coverage(
        results,
        annotations,
        NLI_THRESHOLD,
    )

    output = {
        "experiment": "nli_semantic_component_coverage",
        "method": (
            "Manually decomposed question components compared "
            "against retrieved chunks using NLI entailment."
        ),
        "prediction_inputs": [
            "question component text",
            "retrieved evidence chunk text",
        ],
        "ground_truth_source": "component_annotations.json",
        "report": report,
        "warning": (
            "This is an oracle-decomposed experiment. Human-defined "
            "component descriptions are supplied to the NLI model. "
            "The experiment does not evaluate automatic question "
            "decomposition or generalization to new documents."
        ),
    }

    print_report(report)

    with OUTPUT_PATH.open("w", encoding="utf-8") as file:
        json.dump(output, file, indent=4)

    print(f"\nResults saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
