
import json
import re
import argparse
from pathlib import Path
from collections import Counter

PROJECT_ROOT = Path(__file__).resolve().parents[2]

import sys
sys.path.insert(0, str(PROJECT_ROOT))

from app.generation.evidence_verifier import predict_nli_probabilities

EVALUATION_DIR = PROJECT_ROOT / "test" / "evaluation"

ANNOTATIONS_PATH = EVALUATION_DIR / "ese_proposition_annotations.json"
RETRIEVAL_PATH = EVALUATION_DIR / "evidence_evaluation_results.json"

OUTPUT_PATH = EVALUATION_DIR / "ese_sentence_level_results.json"

THRESHOLD = 0.70
WINDOW_SIZES = (1, 2, 3)


def load_json(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def save_json(path, data):
    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4, ensure_ascii=False)


def normalize_text(text):
    return re.sub(r"\s+", " ", text).strip()


def split_sentences(text):
    """
    Split extracted PDF text into approximate sentences.

    Handles common PDF extraction problems such as bullets,
    missing spaces and line breaks.
    """
    text = normalize_text(text)

    # Introduce boundaries around common bullet separators.
    text = re.sub(
        r"\s*[•▪◦]\s*",
        ". ",
        text
    )

    # Split after sentence-ending punctuation.
    parts = re.split(
        r"(?<=[.!?])\s+",
        text
    )

    sentences = []

    for part in parts:
        part = normalize_text(part)

        if len(part) >= 15:
            sentences.append(part)

    return sentences


def get_case_id(case):
    return str(case.get("case_id", case.get("id", "")))


def build_retrieval_lookup(retrieval_data):
    return {
        get_case_id(case): case
        for case in retrieval_data["results"]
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
            chunk.get("page")
        ),
    }


def generate_passages(sentences):
    """
    Generate individual sentences and consecutive windows.
    """
    passages = []

    for window_size in WINDOW_SIZES:

        for start in range(
            len(sentences) - window_size + 1
        ):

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


def evaluate_passage(passage, proposition):
    scores = predict_nli_probabilities(
        premise=passage,
        hypothesis=proposition,
    )

    return {
        "entailment": float(scores["entailment"]),
        "contradiction": float(scores["contradiction"]),
        "neutral": float(scores["neutral"]),
    }


def get_prediction(scores):
    """
    Conservative classification:
    entailment or contradiction must exceed threshold.
    """
    if scores["entailment"] >= THRESHOLD:
        return "supported"

    if scores["contradiction"] >= THRESHOLD:
        return "contradicted"

    return "not_supported"


def calculate_metrics(propositions):
    tp = tn = fp = fn = 0

    for item in propositions:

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
        if precision + recall
        else 0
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


def evaluate_dataset():

    annotations = load_json(ANNOTATIONS_PATH)
    retrieval_data = load_json(RETRIEVAL_PATH)

    retrieval_lookup = build_retrieval_lookup(
        retrieval_data
    )

    all_results = []

    print("=" * 100)
    print("SENTENCE-LEVEL EVIDENCE SUFFICIENCY EVALUATION")
    print("=" * 100)

    for case in annotations:

        case_id = str(case["case_id"])

        retrieval_case = retrieval_lookup.get(case_id)

        if retrieval_case is None:
            print(f"WARNING: Retrieval case {case_id} not found.")
            continue

        retrieved_chunks = retrieval_case.get(
            "retrieved_chunks", []
        )

        case_results = []

        print(f"\nCASE {case_id}")

        for proposition_item in case["propositions"]:

            proposition = proposition_item["proposition"]

            expected_supported = proposition_item[
                "expected_supported"
            ]

            candidates = []

            full_chunk_candidates = []

            # Process every retrieved chunk.
            for rank, chunk in enumerate(
                retrieved_chunks,
                start=1
            ):

                chunk_text = normalize_text(
                    get_chunk_text(chunk)
                )

                if not chunk_text:
                    continue

                metadata = get_chunk_metadata(
                    chunk,
                    rank
                )

                # Full chunk baseline.
                full_scores = evaluate_passage(
                    chunk_text,
                    proposition
                )

                full_chunk_candidates.append({
                    **metadata,
                    "text": chunk_text,
                    "scores": full_scores,
                })

                # Sentence-level passages.
                sentences = split_sentences(
                    chunk_text
                )

                passages = generate_passages(
                    sentences
                )

                for passage in passages:

                    scores = evaluate_passage(
                        passage["text"],
                        proposition
                    )

                    candidates.append({
                        **metadata,
                        **passage,
                        "scores": scores,
                    })

            if not candidates:
                print(
                    f"  WARNING: No evidence passages for proposition."
                )
                continue

            # Best individual/window evidence.
            candidates.sort(
                key=lambda x: x["scores"]["entailment"],
                reverse=True,
            )

            best_sentence = candidates[0]

            # Best full-chunk evidence.
            full_chunk_candidates.sort(
                key=lambda x: x["scores"]["entailment"],
                reverse=True,
            )

            best_chunk = (
                full_chunk_candidates[0]
                if full_chunk_candidates
                else None
            )

            sentence_prediction = get_prediction(
                best_sentence["scores"]
            )

            chunk_prediction = (
                get_prediction(best_chunk["scores"])
                if best_chunk
                else "not_supported"
            )

            result = {
                "proposition": proposition,
                "expected_supported": expected_supported,

                "chunk_level": {
                    "predicted_status": chunk_prediction,
                    "predicted_supported": (
                        chunk_prediction == "supported"
                    ),
                    "best_evidence": best_chunk,
                },

                "sentence_level": {
                    "predicted_status": sentence_prediction,
                    "predicted_supported": (
                        sentence_prediction == "supported"
                    ),
                    "best_evidence": best_sentence,
                },

                "top_3_sentence_candidates": candidates[:3],
            }

            case_results.append(result)

            print(
                f"  Expected: {expected_supported} | "
                f"Chunk: {chunk_prediction} | "
                f"Sentence: {sentence_prediction} | "
                f"Best entailment: "
                f"{best_sentence['scores']['entailment']:.4f}"
            )

        all_results.append({
            "case_id": case_id,
            "propositions": case_results,
        })

    # Flatten proposition results.
    flat_results = [
        proposition
        for case in all_results
        for proposition in case["propositions"]
    ]

    # Metrics.
    chunk_metrics = calculate_metrics([
        {
            "expected_supported": item["expected_supported"],
            "predicted_supported": item["chunk_level"][
                "predicted_supported"
            ],
        }
        for item in flat_results
    ])

    sentence_metrics = calculate_metrics([
        {
            "expected_supported": item["expected_supported"],
            "predicted_supported": item["sentence_level"][
                "predicted_supported"
            ],
        }
        for item in flat_results
    ])

    # Window-size analysis.
    window_metrics = {}

    for window_size in WINDOW_SIZES:

        window_items = []

        for item in flat_results:

            candidates = [
                candidate
                for candidate in item["top_3_sentence_candidates"]
                if candidate["window_size"] == window_size
            ]

            if not candidates:
                continue

            best = max(
                candidates,
                key=lambda x: x["scores"]["entailment"]
            )

            prediction = get_prediction(
                best["scores"]
            )

            window_items.append({
                "expected_supported": item["expected_supported"],
                "predicted_supported": (
                    prediction == "supported"
                ),
            })

        window_metrics[str(window_size)] = (
            calculate_metrics(window_items)
        )

    output = {
        "experiment": "sentence_level_evidence_sufficiency",
        "threshold": THRESHOLD,
        "window_sizes": list(WINDOW_SIZES),
        "evaluation_cases": len(all_results),
        "total_propositions": len(flat_results),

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
        help="NLI classification threshold",
    )

    args = parser.parse_args()

    if not 0 < args.threshold <= 1:
        raise ValueError("Threshold must be between 0 and 1.")

    THRESHOLD = args.threshold

    evaluate_dataset()
