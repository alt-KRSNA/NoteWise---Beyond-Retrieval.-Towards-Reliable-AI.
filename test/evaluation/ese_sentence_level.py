
import argparse
import json
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from app.generation.evidence_verifier import predict_nli_probabilities


EVALUATION_DIR = PROJECT_ROOT / "test" / "evaluation"

ANNOTATIONS_PATH = EVALUATION_DIR / "ese_proposition_annotations.json"
RETRIEVAL_PATH = EVALUATION_DIR / "evidence_evaluation_results.json"
OUTPUT_PATH = EVALUATION_DIR / "ese_sentence_level_results.json"

THRESHOLD = 0.70
WINDOW_SIZES = (1, 2, 3)


# ---------------------------------------------------------
# FILE UTILITIES
# ---------------------------------------------------------

def load_json(path):
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4, ensure_ascii=False)


# ---------------------------------------------------------
# DATA NORMALIZATION
# ---------------------------------------------------------

def normalize_text(text):
    return re.sub(r"\s+", " ", str(text)).strip()


def get_case_id(case):
    return str(case.get("case_id", case.get("id", "")))


def extract_annotation_cases(annotations):
    if not isinstance(annotations, dict):
        raise ValueError("Annotation JSON must be a dictionary.")

    cases = annotations.get("cases")

    if isinstance(cases, dict):
        normalized_cases = []

        for case_id, case_data in cases.items():
            if not isinstance(case_data, dict):
                raise ValueError(
                    f"Invalid annotation case: {case_id}"
                )

            normalized_cases.append({
                **case_data,
                "case_id": str(case_id),
            })

        return normalized_cases

    if isinstance(cases, list):
        return cases

    raise ValueError(
        "'cases' must contain a dictionary or a list."
    )


def build_retrieval_lookup(retrieval_data):
    if not isinstance(retrieval_data, dict):
        raise ValueError("Retrieval JSON must be a dictionary.")

    results = retrieval_data.get("results", [])

    if not isinstance(results, list):
        raise ValueError("'results' must be a list.")

    return {
        get_case_id(case): case
        for case in results
        if isinstance(case, dict) and get_case_id(case)
    }


def get_chunk_text(chunk):
    return (
        chunk.get("text")
        or chunk.get("content")
        or chunk.get("chunk_text")
        or ""
    )


def get_chunk_metadata(chunk, rank):
    return {
        "rank": rank,
        "chunk_id": chunk.get("chunk_id"),
        "page_number": chunk.get(
            "page_number",
            chunk.get("page"),
        ),
    }


# ---------------------------------------------------------
# SENTENCE AND WINDOW GENERATION
# ---------------------------------------------------------

def split_sentences(text):
    text = normalize_text(text)

    # Handle common PDF bullet characters.
    text = re.sub(r"\s*[•▪◦]\s*", ". ", text)

    parts = re.split(r"(?<=[.!?])\s+", text)

    return [
        normalize_text(part)
        for part in parts
        if len(normalize_text(part)) >= 15
    ]


def generate_passages(sentences):
    passages = []

    for window_size in WINDOW_SIZES:
        for start in range(len(sentences) - window_size + 1):

            passage = normalize_text(
                " ".join(
                    sentences[start:start + window_size]
                )
            )

            if not passage:
                continue

            passages.append({
                "window_size": window_size,
                "sentence_start": start,
                "sentence_end": start + window_size - 1,
                "text": passage,
            })

    return passages


# ---------------------------------------------------------
# NLI EVALUATION
# ---------------------------------------------------------

def evaluate_passage(passage, proposition):
    scores = predict_nli_probabilities(
        premise=passage,
        hypothesis=proposition,
    )

    required_labels = {
        "entailment",
        "contradiction",
        "neutral",
    }

    if not required_labels.issubset(scores):
        raise ValueError(
            f"Unexpected NLI labels: {list(scores.keys())}"
        )

    return {
        "entailment": float(scores["entailment"]),
        "contradiction": float(scores["contradiction"]),
        "neutral": float(scores["neutral"]),
    }


def get_prediction(scores):
    if scores["entailment"] >= THRESHOLD:
        return "supported"

    if scores["contradiction"] >= THRESHOLD:
        return "contradicted"

    return "not_supported"


# ---------------------------------------------------------
# METRICS
# ---------------------------------------------------------

def calculate_metrics(items):
    tp = tn = fp = fn = 0

    for item in items:
        actual = item["expected_supported"]
        predicted = item["predicted_supported"]

        if actual and predicted:
            tp += 1
        elif not actual and not predicted:
            tn += 1
        elif not actual and predicted:
            fp += 1
        else:
            fn += 1

    total = tp + tn + fp + fn

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    specificity = tn / (tn + fp) if tn + fp else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    accuracy = (tp + tn) / total if total else 0

    balanced_accuracy = (
        (recall + specificity) / 2
    )

    return {
        "true_positive": tp,
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn,
        "total": total,
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "specificity": round(specificity, 4),
        "f1_score": round(f1, 4),
        "balanced_accuracy": round(balanced_accuracy, 4),
    }


# ---------------------------------------------------------
# PROPOSITION EVALUATION
# ---------------------------------------------------------

def evaluate_proposition(proposition_item, retrieved_chunks):
    proposition = proposition_item["proposition"]
    expected_supported = proposition_item["expected_supported"]

    if not isinstance(expected_supported, bool):
        raise ValueError(
            "expected_supported must be a boolean."
        )

    full_chunk_candidates = []
    sentence_candidates = []

    for rank, chunk in enumerate(retrieved_chunks, start=1):
        chunk_text = normalize_text(get_chunk_text(chunk))

        if not chunk_text:
            continue

        metadata = get_chunk_metadata(chunk, rank)

        # Full-chunk NLI evaluation.
        full_scores = evaluate_passage(
            chunk_text,
            proposition,
        )

        full_chunk_candidates.append({
            **metadata,
            "text": chunk_text,
            "scores": full_scores,
        })

        # Sentence and multi-sentence evaluation.
        sentences = split_sentences(chunk_text)
        passages = generate_passages(sentences)

        for passage in passages:
            scores = evaluate_passage(
                passage["text"],
                proposition,
            )

            sentence_candidates.append({
                **metadata,
                **passage,
                "scores": scores,
            })

    # Best full-chunk evidence.
    full_chunk_candidates.sort(
        key=lambda item: item["scores"]["entailment"],
        reverse=True,
    )

    best_chunk = (
        full_chunk_candidates[0]
        if full_chunk_candidates else None
    )

    chunk_prediction = (
        get_prediction(best_chunk["scores"])
        if best_chunk else "not_supported"
    )

    # Best sentence/window evidence overall.
    sentence_candidates.sort(
        key=lambda item: item["scores"]["entailment"],
        reverse=True,
    )

    best_sentence = (
        sentence_candidates[0]
        if sentence_candidates else None
    )

    sentence_prediction = (
        get_prediction(best_sentence["scores"])
        if best_sentence else "not_supported"
    )

    # IMPORTANT:
    # Calculate the best candidate separately for each window size.
    # Do not filter the top-three overall candidates.

    window_results = {}

    for window_size in WINDOW_SIZES:
        matching_candidates = [
            candidate
            for candidate in sentence_candidates
            if candidate["window_size"] == window_size
        ]

        best = (
            max(
                matching_candidates,
                key=lambda item: item["scores"]["entailment"],
            )
            if matching_candidates else None
        )

        prediction = (
            get_prediction(best["scores"])
            if best else "not_supported"
        )

        window_results[str(window_size)] = {
            "predicted_status": prediction,
            "predicted_supported": prediction == "supported",
            "best_evidence": best,
            "candidate_count": len(matching_candidates),
        }

    return {
        "proposition": proposition,
        "expected_supported": expected_supported,

        "chunk_level": {
            "predicted_status": chunk_prediction,
            "predicted_supported": chunk_prediction == "supported",
            "best_evidence": best_chunk,
        },

        "sentence_level": {
            "predicted_status": sentence_prediction,
            "predicted_supported": sentence_prediction == "supported",
            "best_evidence": best_sentence,
        },

        "window_results": window_results,

        "top_3_sentence_candidates": sentence_candidates[:3],

        "candidate_count": len(sentence_candidates),
    }


# ---------------------------------------------------------
# MAIN EVALUATION
# ---------------------------------------------------------

def evaluate_dataset():
    annotations = load_json(ANNOTATIONS_PATH)
    retrieval_data = load_json(RETRIEVAL_PATH)

    annotation_cases = extract_annotation_cases(annotations)
    retrieval_lookup = build_retrieval_lookup(retrieval_data)

    all_results = []

    print("=" * 100)
    print("SENTENCE-LEVEL EVIDENCE SUFFICIENCY EVALUATION")
    print("=" * 100)

    print(f"Annotation cases: {len(annotation_cases)}")
    print(f"Retrieval cases: {len(retrieval_lookup)}")
    print(f"Threshold: {THRESHOLD}")

    for case in annotation_cases:
        case_id = get_case_id(case)

        if not case_id:
            print("WARNING: Case without ID skipped.")
            continue

        retrieval_case = retrieval_lookup.get(case_id)

        if retrieval_case is None:
            print(f"WARNING: Retrieval case {case_id} not found.")
            continue

        retrieved_chunks = retrieval_case.get(
            "retrieved_chunks", []
        )

        case_results = []

        print(f"\nCASE {case_id}")

        for proposition_item in case.get("propositions", []):
            result = evaluate_proposition(
                proposition_item,
                retrieved_chunks,
            )

            case_results.append(result)

            sentence_level = result["sentence_level"]

            best_evidence = sentence_level["best_evidence"]

            best_score = (
                best_evidence["scores"]["entailment"]
                if best_evidence else 0.0
            )

            print(
                f"  Expected: {result['expected_supported']} | "
                f"Chunk: {result['chunk_level']['predicted_status']} | "
                f"Sentence: {sentence_level['predicted_status']} | "
                f"Best entailment: {best_score:.4f}"
            )

        all_results.append({
            "case_id": case_id,
            "question": case.get("question", ""),
            "propositions": case_results,
        })

    flat_results = [
        proposition
        for case in all_results
        for proposition in case["propositions"]
    ]

    if not flat_results:
        raise RuntimeError("No propositions were evaluated.")

    # Chunk-level metrics.
    chunk_metrics = calculate_metrics([
        {
            "expected_supported": item["expected_supported"],
            "predicted_supported": item["chunk_level"][
                "predicted_supported"
            ],
        }
        for item in flat_results
    ])

    # Sentence-level metrics.
    sentence_metrics = calculate_metrics([
        {
            "expected_supported": item["expected_supported"],
            "predicted_supported": item["sentence_level"][
                "predicted_supported"
            ],
        }
        for item in flat_results
    ])

    # Independent window-size metrics.
    window_metrics = {}

    for window_size in WINDOW_SIZES:
        window_items = []

        for item in flat_results:
            window_result = item["window_results"][str(window_size)]

            window_items.append({
                "expected_supported": item["expected_supported"],
                "predicted_supported": window_result[
                    "predicted_supported"
                ],
            })

        window_metrics[str(window_size)] = calculate_metrics(
            window_items
        )

    output = {
        "experiment": "sentence_level_evidence_sufficiency",
        "threshold": THRESHOLD,
        "window_sizes": list(WINDOW_SIZES),
        "evaluation_cases": len(all_results),
        "total_propositions": len(flat_results),

        "methodology": {
            "chunk_level": "Maximum entailment across retrieved full chunks.",
            "sentence_level": "Maximum entailment across all generated sentence windows.",
            "window_level": "Maximum entailment independently calculated for each window size.",
            "classification_threshold": THRESHOLD,
            "warning": (
                "Maximum entailment is an experimental retrieval signal. "
                "A high score does not independently establish semantic relevance."
            ),
        },

        "chunk_level_metrics": chunk_metrics,
        "sentence_level_metrics": sentence_metrics,
        "window_size_metrics": window_metrics,

        "cases": all_results,
    }

    save_json(OUTPUT_PATH, output)

    print("\n" + "=" * 100)
    print("FINAL COMPARISON")
    print("=" * 100)

    print("\nCHUNK-LEVEL BASELINE")
    print(json.dumps(chunk_metrics, indent=4))

    print("\nSENTENCE-LEVEL")
    print(json.dumps(sentence_metrics, indent=4))

    print("\nWINDOW-SIZE METRICS")
    print(json.dumps(window_metrics, indent=4))

    print("\nResults saved to:")
    print(OUTPUT_PATH)

    print("\nEVALUATION COMPLETED")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--threshold",
        type=float,
        default=THRESHOLD,
        help="NLI classification threshold.",
    )

    args = parser.parse_args()

    if not 0 < args.threshold <= 1:
        raise ValueError("Threshold must be between 0 and 1.")

    THRESHOLD = args.threshold

    evaluate_dataset()
