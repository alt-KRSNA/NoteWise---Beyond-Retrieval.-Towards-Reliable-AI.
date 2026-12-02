
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EVALUATION_DIR = PROJECT_ROOT / "test" / "evaluation"

INPUT_PATH = EVALUATION_DIR / "ese_sentence_level_results.json"
OUTPUT_PATH = EVALUATION_DIR / "ese_threshold_analysis_results.json"

THRESHOLDS = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90]


def load_json(path):
    if not path.exists():
        raise FileNotFoundError(f"Missing input file: {path}")

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def classify(scores, threshold):
    if not scores:
        return False

    if scores.get("entailment", 0.0) >= threshold:
        return True

    return False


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

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    accuracy = (tp + tn) / total if total else 0.0

    return {
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "total": total,
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "specificity": round(specificity, 4),
        "f1_score": round(f1, 4),
        "balanced_accuracy": round((recall + specificity) / 2, 4),
    }


def extract_evidence(item, level, window_size=None):
    if level == "chunk":
        result = item.get("chunk_level", {})
    elif level == "sentence":
        result = item.get("sentence_level", {})
    else:
        result = item.get("window_results", {}).get(str(window_size), {})

    evidence = result.get("best_evidence")

    if not evidence:
        return None

    return evidence.get("scores")


def build_items(data, level, threshold, window_size=None):
    items = []

    for case in data.get("cases", []):
        for proposition in case.get("propositions", []):
            scores = extract_evidence(
                proposition,
                level,
                window_size,
            )

            items.append({
                "expected_supported": proposition["expected_supported"],
                "predicted_supported": classify(scores, threshold),
            })

    return items


def run_analysis():
    data = load_json(INPUT_PATH)

    results = {}

    for threshold in THRESHOLDS:
        results[str(threshold)] = {
            "chunk_level": calculate_metrics(
                build_items(data, "chunk", threshold)
            ),
            "sentence_level": calculate_metrics(
                build_items(data, "sentence", threshold)
            ),
            "window_sizes": {
                str(size): calculate_metrics(
                    build_items(data, "window", threshold, size)
                )
                for size in data.get("window_sizes", [1, 2, 3])
            },
        }

    output = {
        "experiment": "ese_threshold_sensitivity_analysis",
        "source": INPUT_PATH.name,
        "thresholds": THRESHOLDS,
        "results": results,
        "limitations": [
            "Thresholds are evaluated on the same annotated dataset.",
            "The results are exploratory, not independent validation.",
            "Only the saved maximum entailment score per evidence level is reused.",
            "No new NLI inference is performed.",
        ],
    }

    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        json.dump(output, file, indent=4, ensure_ascii=False)

    print("=" * 80)
    print("THRESHOLD SENSITIVITY ANALYSIS")
    print("=" * 80)

    for threshold, result in results.items():
        print(
            f"\nThreshold {threshold} | "
            f"Sentence F1: {result['sentence_level']['f1_score']} | "
            f"Sentence Recall: {result['sentence_level']['recall']} | "
            f"Sentence Precision: {result['sentence_level']['precision']}"
        )

    print(f"\nSaved: {OUTPUT_PATH}")


if __name__ == "__main__":
    run_analysis()
