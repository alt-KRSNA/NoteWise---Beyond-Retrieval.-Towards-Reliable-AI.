
import json
from pathlib import Path
from statistics import mean


BASE_DIR = Path(__file__).parent

RESULTS_PATH = BASE_DIR / "evidence_evaluation_results.json"
ANNOTATIONS_PATH = BASE_DIR / "evidence_annotations.json"

OUTPUT_PATH = BASE_DIR / "retrieval_signal_analysis.json"


def load_json(path):
    """Load and return JSON data from a file."""

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def analyze_retrieval_signals(results, annotations):
    """
    Calculate retrieval-related signals for each evaluation case.

    Signals:
    - Top-1 similarity score
    - Mean similarity across retrieved chunks
    - Top-1 versus last-rank score gap
    - Number of retrieved chunks
    - Human-annotated first supporting rank
    """

    if not isinstance(results, dict):
        raise ValueError("Evaluation results must be a dictionary.")

    if not isinstance(annotations, dict):
        raise ValueError("Evidence annotations must be a dictionary.")

    evaluation_cases = results.get("results")

    if not isinstance(evaluation_cases, list) or not evaluation_cases:
        raise ValueError("No evaluation cases found.")

    case_results = []
    grouped = {}

    for case in evaluation_cases:

        case_id = str(case["case_id"])
        chunks = case.get("retrieved_chunks", [])

        if not chunks:
            raise ValueError(
                f"Case {case_id} has no retrieved chunks."
            )

        annotation = annotations.get(case_id)

        if annotation is None:
            raise ValueError(
                f"Missing evidence annotation for case {case_id}."
            )

        label = annotation["label"]

        if label != case["expected_label"]:
            raise ValueError(
                f"Label mismatch for case {case_id}: "
                f"results={case['expected_label']}, "
                f"annotation={label}"
            )

        scores = [
            float(chunk["similarity_score"])
            for chunk in chunks
        ]

        top1_score = scores[0]
        top3_mean = mean(scores)
        score_gap = scores[0] - scores[-1]

        case_analysis = {
            "case_id": int(case_id),
            "question": case["question"],
            "label": label,
            "top1_score": top1_score,
            "mean_retrieval_score": top3_mean,
            "top1_last_score_gap": score_gap,
            "retrieved_chunk_count": len(chunks),
            "first_supporting_rank": annotation[
                "first_supporting_rank"
            ],
        }

        case_results.append(case_analysis)

        grouped.setdefault(label, []).append(case_analysis)

    category_summary = {}

    for label, cases in grouped.items():

        top1_scores = [
            case["top1_score"] for case in cases
        ]

        mean_scores = [
            case["mean_retrieval_score"] for case in cases
        ]

        score_gaps = [
            case["top1_last_score_gap"] for case in cases
        ]

        category_summary[label] = {
            "case_count": len(cases),
            "mean_top1_score": mean(top1_scores),
            "min_top1_score": min(top1_scores),
            "max_top1_score": max(top1_scores),
            "mean_top3_score": mean(mean_scores),
            "mean_score_gap": mean(score_gaps),
        }

    return {
        "dataset_size": len(case_results),
        "category_summary": category_summary,
        "case_results": case_results,
    }


def print_report(report):

    print("\n" + "=" * 78)
    print("NOTEWISE — RETRIEVAL SIGNAL ANALYSIS")
    print("=" * 78)

    print(f"Evaluation cases: {report['dataset_size']}")

    print("\nCATEGORY-LEVEL ANALYSIS")
    print("-" * 78)

    header = (
        f"{'Category':<18}"
        f"{'Cases':>7}"
        f"{'Top-1 Mean':>14}"
        f"{'Top-3 Mean':>14}"
        f"{'Score Gap':>13}"
    )

    print(header)
    print("-" * 78)

    for label, metrics in report["category_summary"].items():

        print(
            f"{label:<18}"
            f"{metrics['case_count']:>7}"
            f"{metrics['mean_top1_score']:>14.4f}"
            f"{metrics['mean_top3_score']:>14.4f}"
            f"{metrics['mean_score_gap']:>13.4f}"
        )

    print("\nCASE-LEVEL ANALYSIS")
    print("-" * 78)

    print(
        f"{'Case':<7}"
        f"{'Category':<18}"
        f"{'Top-1':>10}"
        f"{'Top-3 Mean':>13}"
        f"{'First Support':>16}"
    )

    print("-" * 78)

    for case in report["case_results"]:

        first_rank = case["first_supporting_rank"]

        first_rank_text = (
            str(first_rank)
            if first_rank is not None
            else "None"
        )

        print(
            f"{case['case_id']:<7}"
            f"{case['label']:<18}"
            f"{case['top1_score']:>10.4f}"
            f"{case['mean_retrieval_score']:>13.4f}"
            f"{first_rank_text:>16}"
        )

    print("=" * 78)


def main():

    results = load_json(RESULTS_PATH)
    annotations = load_json(ANNOTATIONS_PATH)

    report = analyze_retrieval_signals(
        results,
        annotations,
    )

    print_report(report)

    with OUTPUT_PATH.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print(f"\nAnalysis saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
