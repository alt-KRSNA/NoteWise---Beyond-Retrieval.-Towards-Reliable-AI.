import re

import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
)


MODEL_NAME = "cross-encoder/nli-deberta-v3-base"
DEFAULT_THRESHOLD = 0.70

_model = None
_tokenizer = None
_device = None


# Matches single or grouped citations inside square brackets.
# Examples:
# [Source 1, Page 36]
# [Source 1, Page 36; Source 2, Page 10]
CITATION_GROUP_PATTERN = re.compile(
    r"\[\s*Source\s+\d+\s*,\s*Page\s+\d+"
    r"(?:\s*;\s*Source\s+\d+\s*,\s*Page\s+\d+)*\s*\]",
    re.IGNORECASE,
)


def load_nli_model():
    """
    Load the NLI model only when semantic verification is requested.
    """

    global _model, _tokenizer, _device

    if _model is None:
        _device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        _tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

        _model = AutoModelForSequenceClassification.from_pretrained(
            MODEL_NAME
        )

        _model.to(_device)
        _model.eval()

        labels = {
            str(label).lower()
            for label in _model.config.id2label.values()
        }

        expected_labels = {
            "entailment",
            "contradiction",
            "neutral",
        }

        if not expected_labels.issubset(labels):
            raise RuntimeError(
                f"NLI model labels are incomplete. "
                f"Expected {expected_labels}, got {labels}."
            )

    return _model, _tokenizer, _device


def _run_nli(premise, hypothesis):
    """
    Run the NLI model and return probabilities for all three classes.
    """

    if not isinstance(premise, str) or not premise.strip():
        raise ValueError("Premise must be a non-empty string.")

    if not isinstance(hypothesis, str) or not hypothesis.strip():
        raise ValueError("Hypothesis must be a non-empty string.")

    model, tokenizer, device = load_nli_model()

    inputs = tokenizer(
        premise,
        hypothesis,
        return_tensors="pt",
        truncation=True,
        max_length=512,
    )

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    with torch.no_grad():
        outputs = model(**inputs)

    probabilities = torch.softmax(outputs.logits, dim=-1)[0]

    scores = {}

    for index, label in model.config.id2label.items():
        label = str(label).lower()

        if label not in {"entailment", "contradiction", "neutral"}:
            raise RuntimeError(f"Unexpected NLI label: {label}")

        scores[label] = float(probabilities[int(index)].item())

    if set(scores) != {"entailment", "contradiction", "neutral"}:
        raise RuntimeError(
            f"NLI model labels are incomplete or duplicated: {scores.keys()}"
        )

    return scores


def predict_nli(premise, hypothesis):
    """
    Compare evidence (premise) with a generated claim (hypothesis).

    Returns the predicted NLI label and the probability of that
    winning class. Kept for compatibility with existing callers.
    """

    scores = _run_nli(premise, hypothesis)

    label = max(scores, key=scores.get)
    return label, scores[label]


def predict_nli_probabilities(premise, hypothesis):
    """
    Return probabilities for entailment, contradiction and neutral.

    Unlike predict_nli(), this preserves all class probabilities,
    including probabilities for classes that did not win.
    """

    return _run_nli(premise, hypothesis)


def split_into_claims(answer):
    """
    Split a generated answer into individual sentences.

    Citation references are removed before claim extraction.
    This is a simple baseline sentence splitter.
    """

    if not isinstance(answer, str) or not answer.strip():
        raise ValueError("Answer must be a non-empty string.")

    answer = CITATION_GROUP_PATTERN.sub("", answer)

    answer = re.sub(r"\s+", " ", answer)
    answer = re.sub(r"\s+([,.!?;:])", r"\1", answer)

    sentences = re.split(r"(?<=[.!?])\s+", answer.strip())

    claims = []

    for sentence in sentences:
        sentence = sentence.strip()

        sentence = re.sub(
            r"^(?:[-*•]|\d+[.)])\s*",
            "",
            sentence,
        )

        if sentence:
            claims.append(sentence)

    return claims


def verify_claims(
    answer,
    retrieved_chunks,
    threshold=DEFAULT_THRESHOLD,
):
    """
    Verify generated claims against retrieved evidence.

    Each claim is compared against every retrieved chunk.

    A claim is:
    - supported if its highest entailment probability reaches threshold
    - contradicted if its highest contradiction probability reaches threshold
    - not_supported otherwise

    This is an experimental NLI baseline, not a guarantee
    of factual correctness.
    """

    if not isinstance(answer, str) or not answer.strip():
        raise ValueError("Answer must be a non-empty string.")

    if not isinstance(retrieved_chunks, list):
        raise ValueError("Retrieved chunks must be a list.")

    if (
        not isinstance(threshold, (int, float))
        or isinstance(threshold, bool)
        or not 0 < threshold <= 1
    ):
        raise ValueError(
            "Threshold must be greater than 0 and at most 1."
        )

    claims = split_into_claims(answer)
    results = []

    for claim in claims:
        best_entailment = None
        best_contradiction = None
        best_neutral = None

        for chunk in retrieved_chunks:
            evidence = chunk.get("text")

            if not isinstance(evidence, str) or not evidence.strip():
                continue

            scores = predict_nli_probabilities(
                premise=evidence,
                hypothesis=claim,
            )

            for label, score in scores.items():
                if label == "entailment":
                    if (
                        best_entailment is None
                        or score > best_entailment["score"]
                    ):
                        best_entailment = {
                            "score": score,
                            "chunk": chunk,
                        }

                elif label == "contradiction":
                    if (
                        best_contradiction is None
                        or score > best_contradiction["score"]
                    ):
                        best_contradiction = {
                            "score": score,
                            "chunk": chunk,
                        }

                elif label == "neutral":
                    if (
                        best_neutral is None
                        or score > best_neutral["score"]
                    ):
                        best_neutral = {
                            "score": score,
                            "chunk": chunk,
                        }

        if (
            best_entailment is not None
            and best_entailment["score"] >= threshold
        ):
            status = "supported"
            best_match = best_entailment

        elif (
            best_contradiction is not None
            and best_contradiction["score"] >= threshold
        ):
            status = "contradicted"
            best_match = best_contradiction

        else:
            status = "not_supported"

            candidates = [
                item
                for item in (
                    best_entailment,
                    best_contradiction,
                    best_neutral,
                )
                if item is not None
            ]

            best_match = (
                max(candidates, key=lambda item: item["score"])
                if candidates
                else None
            )

        evidence_reference = None

        if best_match is not None:
            chunk = best_match["chunk"]

            evidence_reference = {
                "document_id": chunk.get("document_id"),
                "chunk_id": chunk.get("chunk_id"),
                "page_number": chunk.get("page_number"),
            }

        results.append({
            "claim": claim,
            "status": status,
            "score": (
                best_match["score"]
                if best_match is not None
                else None
            ),
            "evidence": evidence_reference,
        })

    return {
        "model": MODEL_NAME,
        "threshold": threshold,
        "total_claims": len(results),
        "supported_count": sum(
            item["status"] == "supported" for item in results
        ),
        "contradicted_count": sum(
            item["status"] == "contradicted" for item in results
        ),
        "not_supported_count": sum(
            item["status"] == "not_supported" for item in results
        ),
        "claims": results,
    }
