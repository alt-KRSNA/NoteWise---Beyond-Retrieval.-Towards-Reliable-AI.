
import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from app.generation.evidence_verifier import (
    predict_nli_probabilities,
)


EVALUATION_DIR = Path(__file__).resolve().parent

RETRIEVAL_RESULTS_PATH = (
    EVALUATION_DIR / "evidence_evaluation_results.json"
)

COMPONENT_ANNOTATIONS_PATH = (
    EVALUATION_DIR / "component_annotations.json"
)

PROPOSITION_ANNOTATIONS_PATH = (
    EVALUATION_DIR / "ese_proposition_annotations.json"
)

OUTPUT_PATH = (
    EVALUATION_DIR / "ese_proposition_coverage_results.json"
)

DEFAULT_THRESHOLD = 0.70


# ---------------------------------------------------------
# FILE UTILITIES
# ---------------------------------------------------------

def load_json(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def save_json(data, path):
    with open(path, "w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            indent=2,
            ensure_ascii=False,
        )


# ---------------------------------------------------------
# ANNOTATION PARSING
# ---------------------------------------------------------

def get_component_supported(component):

    status = component.get("status")

    if status == "supported":
        return True

    if status == "unsupported":
        return False

    raise ValueError(
        f"Unknown component status: {status!r}"
    )


def generate_annotation_template():

    component_data = load_json(
        COMPONENT_ANNOTATIONS_PATH
    )

    cases = component_data["cases"]

    template = {
        "dataset_name": (
            "NoteWise Proposition-Based Evidence Coverage"
        ),
        "version": "1.0",
        "purpose": (
            "Evaluate NLI evidence coverage using complete "
            "factual propositions instead of short component labels."
        ),
        "annotation_guidelines": [
            "Rewrite each component as a complete factual proposition.",
            "Keep the proposition faithful to the original question.",
            "Do not add information beyond the intended answer component.",
            "Keep expected_supported unchanged.",
            "Use one factual statement per proposition.",
        ],
        "cases": {},
    }

    total_propositions = 0

    for case_id, case in cases.items():

        proposition_entries = []

        for component in case["components"]:

            component_text = component["component"]

            supported = get_component_supported(
                component
            )

            proposition_entries.append({
                "original_component": component_text,
                "proposition": "",
                "expected_supported": supported,
            })

            total_propositions += 1

        template["cases"][str(case_id)] = {
            "question": case.get("question", ""),
            "propositions": proposition_entries,
        }

    save_json(
        template,
        PROPOSITION_ANNOTATIONS_PATH,
    )

    print("=" * 70)
    print("PROPOSITION ANNOTATION TEMPLATE CREATED")
    print("=" * 70)

    print(f"Cases:              {len(template['cases'])}")
    print(f"Total propositions: {total_propositions}")
    print(f"File: {PROPOSITION_ANNOTATIONS_PATH}")

    print()
    print("NEXT:")
    print("1. Open ese_proposition_annotations.json")
    print("2. Fill every empty proposition field.")
    print("3. Do not change expected_supported labels.")
    print("4. Run the script with --evaluate.")

    print("=" * 70)


# ---------------------------------------------------------
# ANNOTATION VALIDATION
# ---------------------------------------------------------

def validate_proposition_annotations(data):

    cases = data.get("cases")

    if not isinstance(cases, dict) or not cases:
        raise ValueError(
            "Annotation file must contain a non-empty cases object."
        )

    total = 0

    for case_id, case in cases.items():

        propositions = case.get("propositions")

        if not isinstance(propositions, list):
            raise ValueError(
                f"Case {case_id}: propositions must be a list."
            )

        for index, item in enumerate(
            propositions,
            start=1,
        ):

            proposition = item.get("proposition")

            if (
                not isinstance(proposition, str)
                or not proposition.strip()
            ):
                raise ValueError(
                    f"Case {case_id}, proposition {index} "
                    "is empty. Complete all propositions."
                )

            expected = item.get("expected_supported")

            if not isinstance(expected, bool):
                raise ValueError(
                    f"Case {case_id}, proposition {index}: "
                    "expected_supported must be true or false."
                )

            total += 1

    return total


# ---------------------------------------------------------
# METRICS
# ---------------------------------------------------------

def calculate_metrics(tp, tn, fp, fn):

    total = tp + tn + fp + fn

    accuracy = (
        (tp + tn) / total
        if total else 0.0
    )

    precision = (
        tp / (tp + fp)
        if (tp + fp) else 0.0
    )

    recall = (
        tp / (tp + fn)
        if (tp + fn) else 0.0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) else 0.0
    )

    specificity = (
        tn / (tn + fp)
        if (tn + fp) else 0.0
    )

    balanced_accuracy = (
        recall + specificity
    ) / 2

    return {
        "total": total,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "specificity": specificity,
        "balanced_accuracy": balanced_accuracy,
    }


# ---------------------------------------------------------
# RETRIEVAL RESULT UTILITIES
# ---------------------------------------------------------

def get_case_id(case):

    return str(
        case.get(
            "case_id",
            case.get("id", ""),
        )
    )


def get_retrieved_chunks(case):

    return case.get(
        "retrieved_chunks",
        case.get("chunks", []),
    )


# ---------------------------------------------------------
# PROPOSITION-BASED NLI EVALUATION
# ---------------------------------------------------------

def evaluate_propositions(
    threshold=DEFAULT_THRESHOLD,
):

    retrieval_data = load_json(
        RETRIEVAL_RESULTS_PATH
    )

    annotation_data = load_json(
        PROPOSITION_ANNOTATIONS_PATH
    )

    retrieval_cases = retrieval_data["results"]

    annotation_cases = annotation_data["cases"]

    retrieval_by_id = {
        get_case_id(case): case
        for case in retrieval_cases
    }

    total_propositions = validate_proposition_annotations(
        annotation_data
    )

    tp = tn = fp = fn = 0

    evaluated_cases = []

    for case_id, annotation_case in annotation_cases.items():

        retrieval_case = retrieval_by_id.get(
            str(case_id)
        )

        if retrieval_case is None:
            raise ValueError(
                f"Case {case_id} missing from retrieval results."
            )

        retrieved_chunks = get_retrieved_chunks(
            retrieval_case
        )

        case_results = []

        for item in annotation_case["propositions"]:

            proposition = item["proposition"].strip()

            expected_supported = item["expected_supported"]

            best_entailment = None
            best_entailment_score = 0.0

            highest_nli_score = None
            highest_nli_label = None
            highest_nli_chunk = None

            for rank, chunk in enumerate(
                retrieved_chunks,
                start=1,
            ):

                evidence_text = chunk.get("text", "")

                if (
                    not isinstance(evidence_text, str)
                    or not evidence_text.strip()
                ):
                    continue

                scores = predict_nli_probabilities(
                    premise=evidence_text,
                    hypothesis=proposition,
                )

                # Track entailment probability independently
                # of the winning NLI class.
                entailment_score = scores["entailment"]

                if (
                    best_entailment is None
                    or entailment_score > best_entailment_score
                ):

                    best_entailment_score = entailment_score

                    best_entailment = {
                        "rank": rank,
                        "score": entailment_score,
                        "chunk": chunk,
                        "class_scores": scores,
                    }

                # Track the highest winning-class confidence.
                label = max(
                    scores,
                    key=scores.get,
                )

                score = scores[label]

                if (
                    highest_nli_score is None
                    or score > highest_nli_score
                ):

                    highest_nli_score = score
                    highest_nli_label = label
                    highest_nli_chunk = chunk

            predicted_supported = (
                best_entailment is not None
                and best_entailment_score >= threshold
            )

            # Confusion matrix.
            if expected_supported and predicted_supported:
                tp += 1

            elif not expected_supported and not predicted_supported:
                tn += 1

            elif not expected_supported and predicted_supported:
                fp += 1

            elif expected_supported and not predicted_supported:
                fn += 1

            # Best entailment evidence reference.
            evidence_reference = None

            if best_entailment is not None:

                chunk = best_entailment["chunk"]

                evidence_reference = {
                    "rank": best_entailment["rank"],
                    "document_id": chunk.get("document_id"),
                    "chunk_id": chunk.get("chunk_id"),
                    "page_number": chunk.get("page_number"),
                }

            # Highest winning-class chunk reference.
            highest_nli_chunk_reference = None

            if highest_nli_chunk is not None:

                highest_nli_chunk_reference = {
                    "document_id": highest_nli_chunk.get(
                        "document_id"
                    ),
                    "chunk_id": highest_nli_chunk.get(
                        "chunk_id"
                    ),
                    "page_number": highest_nli_chunk.get(
                        "page_number"
                    ),
                }

            case_results.append({

                "original_component": item.get(
                    "original_component"
                ),

                "proposition": proposition,

                "expected_supported": expected_supported,

                "predicted_supported": predicted_supported,

                "best_entailment_score": (
                    best_entailment_score
                    if best_entailment is not None
                    else None
                ),

                "best_entailment_evidence": evidence_reference,

                "best_entailment_class_scores": (
                    best_entailment["class_scores"]
                    if best_entailment is not None
                    else None
                ),

                "highest_nli_label": highest_nli_label,

                "highest_nli_score": highest_nli_score,

                "highest_nli_chunk": (
                    highest_nli_chunk_reference
                ),
            })

        evaluated_cases.append({

            "case_id": str(case_id),

            "question": retrieval_case.get("question"),

            "total_propositions": len(case_results),

            "actual_supported": sum(
                item["expected_supported"]
                for item in case_results
            ),

            "predicted_supported": sum(
                item["predicted_supported"]
                for item in case_results
            ),

            "propositions": case_results,
        })

    metrics = calculate_metrics(
        tp,
        tn,
        fp,
        fn,
    )

    output = {

        "experiment": "proposition_based_nli_coverage",

        "threshold": threshold,

        "evaluation_cases": len(evaluated_cases),

        "total_propositions": total_propositions,

        "confusion_matrix": {
            "true_positive": tp,
            "true_negative": tn,
            "false_positive": fp,
            "false_negative": fn,
        },

        "metrics": metrics,

        "cases": evaluated_cases,
    }

    save_json(
        output,
        OUTPUT_PATH,
    )

    # -----------------------------------------------------
    # PRINT REPORT
    # -----------------------------------------------------

    print("=" * 70)
    print("NOTEWISE — PROPOSITION-BASED EVIDENCE COVERAGE")
    print("=" * 70)

    print(f"Evaluation cases:       {len(evaluated_cases)}")
    print(f"Total propositions:    {total_propositions}")
    print(f"NLI threshold:         {threshold:.2f}")

    print()

    print("CONFUSION MATRIX")
    print("-" * 50)

    print(f"True positives:         {tp}")
    print(f"True negatives:         {tn}")
    print(f"False positives:        {fp}")
    print(f"False negatives:        {fn}")

    print()

    print("PERFORMANCE METRICS")
    print("-" * 50)

    print(f"Accuracy:               {metrics['accuracy']:.4f}")
    print(f"Precision:              {metrics['precision']:.4f}")
    print(f"Recall:                 {metrics['recall']:.4f}")
    print(f"F1:                     {metrics['f1']:.4f}")
    print(f"Specificity:             {metrics['specificity']:.4f}")

    print(
        "Balanced accuracy:      "
        f"{metrics['balanced_accuracy']:.4f}"
    )

    print()

    print("CASE-LEVEL RESULTS")
    print("-" * 50)

    for case in evaluated_cases:

        print(
            f"Case {case['case_id']}: "
            f"Actual {case['actual_supported']}/"
            f"{case['total_propositions']} supported | "
            f"Predicted {case['predicted_supported']}/"
            f"{case['total_propositions']} supported"
        )

    print()

    print(f"Results saved to: {OUTPUT_PATH}")

    print("=" * 70)

    return output


# ---------------------------------------------------------
# CLI
# ---------------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Proposition-based NLI evidence coverage experiment."
        )
    )

    parser.add_argument(
        "--evaluate",
        action="store_true",
        help="Run proposition-based NLI evaluation.",
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_THRESHOLD,
        help="Entailment threshold (default: 0.70).",
    )

    args = parser.parse_args()

    if not 0 < args.threshold <= 1:
        parser.error(
            "Threshold must be greater than 0 and at most 1."
        )

    if args.evaluate:

        if not PROPOSITION_ANNOTATIONS_PATH.exists():

            print(
                "Annotation template missing. "
                "Generating it now..."
            )

            generate_annotation_template()

            print(
                "\nComplete proposition annotations first, "
                "then run with --evaluate."
            )

            return

        evaluate_propositions(
            threshold=args.threshold
        )

    else:

        generate_annotation_template()


if __name__ == "__main__":
    main()
