
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EVALUATION_DIR = PROJECT_ROOT / "test" / "evaluation"

INPUT_PATH = EVALUATION_DIR / "ese_sentence_level_results.json"
OUTPUT_PATH = EVALUATION_DIR / "ese_relevance_annotations.json"


ANNOTATION_GUIDELINES = {
    "relevant": (
        "Evidence discusses the same concept and provides information "
        "directly useful for answering the proposition."
    ),
    "partially_relevant": (
        "Evidence discusses a related concept but does not provide "
        "enough information to answer the proposition."
    ),
    "irrelevant": (
        "Evidence is unrelated to the proposition or question."
    ),
    "unknown": (
        "Evidence cannot be confidently classified because its content "
        "is incomplete, unclear, or insufficient."
    ),
    "important": (
        "Judge relevance using the question, proposition, and evidence text. "
        "Do not use NLI scores to determine the relevance label."
    )
}


def load_results():
    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Evaluation results not found: {INPUT_PATH}"
        )

    with INPUT_PATH.open("r", encoding="utf-8") as file:
        return json.load(file)


def create_annotation_record(
    case_id,
    proposition_index,
    question,
    proposition,
    method,
    result
):
    if not isinstance(result, dict):
        return None

    evidence = result.get("best_evidence")

    if not isinstance(evidence, dict):
        return None

    evidence_text = evidence.get("text", "").strip()

    if not evidence_text:
        return None

    scores = evidence.get("scores", {})

    return {
        "annotation_id": (
            f"CASE_{case_id}_PROP_{proposition_index}_{method}"
        ),
        "case_id": str(case_id),
        "proposition_index": proposition_index,
        "question": question,
        "proposition": proposition,
        "method": method,
        "evidence": {
            "text": evidence_text,
            "chunk_id": evidence.get("chunk_id"),
            "page_number": evidence.get("page_number"),
            "rank": evidence.get("rank"),
            "window_size": evidence.get("window_size"),
            "sentence_start": evidence.get("sentence_start"),
            "sentence_end": evidence.get("sentence_end")
        },
        "nli_scores_for_later_comparison": {
            "entailment": scores.get("entailment"),
            "contradiction": scores.get("contradiction"),
            "neutral": scores.get("neutral")
        },
        "relevance_label": None,
        "annotation_reason": ""
    }


def build_annotations(data):
    annotations = []

    cases = data.get("cases", [])

    if not isinstance(cases, list):
        raise ValueError("Expected 'cases' to be a list.")

    for case in cases:
        case_id = case.get("case_id", "unknown")
        question = case.get("question", "")

        for proposition_index, proposition_data in enumerate(case.get("propositions", []), start=1):
            proposition = proposition_data.get("proposition", "")

            methods = {
                "chunk_level": proposition_data.get("chunk_level"),
                "sentence_level": proposition_data.get("sentence_level")
            }

            window_results = proposition_data.get(
                "window_results", {}
            )

            for window_size, result in window_results.items():
                methods[f"window_{window_size}"] = result

            for method, result in methods.items():
                record = create_annotation_record(
                    case_id=case_id,
                    proposition_index=proposition_index,
                    question=question,
                    proposition=proposition,
                    method=method,
                    result=result
                )

                if record is not None:
                    annotations.append(record)

    return annotations


def main():
    data = load_results()
    annotations = build_annotations(data)

    if not annotations:
        raise ValueError(
            "No evidence candidates found. Check the source JSON."
        )

    method_counts = {}

    for item in annotations:
        method = item["method"]
        method_counts[method] = method_counts.get(method, 0) + 1

    output = {
        "experiment": "ese_retrieval_relevance",
        "version": "1.0",
        "purpose": (
            "Evaluate retrieval relevance independently of NLI entailment."
        ),
        "source_file": INPUT_PATH.name,
        "annotation_guidelines": ANNOTATION_GUIDELINES,
        "label_values": [
            "relevant",
            "partially_relevant",
            "irrelevant",
            "unknown"
        ],
        "annotation_statistics": {
            "total_candidates": len(annotations),
            "method_distribution": method_counts,
            "completed_annotations": 0
        },
        "annotations": annotations
    }

    OUTPUT_PATH.write_text(
        json.dumps(output, indent=4, ensure_ascii=False),
        encoding="utf-8"
    )

    print("=" * 75)
    print("ESE RETRIEVAL RELEVANCE ANNOTATION BUILDER")
    print("=" * 75)

    print(f"Total candidates: {len(annotations)}")

    for method, count in method_counts.items():
        print(f"{method}: {count}")

    print(f"\nOutput: {OUTPUT_PATH}")
    print("\nAll relevance labels are initially NULL.")
    print("Manually annotate them before running relevance evaluation.")


if __name__ == "__main__":
    main()
