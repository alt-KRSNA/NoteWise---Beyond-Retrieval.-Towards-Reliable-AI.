
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EVALUATION_DIR = PROJECT_ROOT / "test" / "evaluation"

OUTPUT_JSON = EVALUATION_DIR / "ese_experiment_comparison.json"
OUTPUT_MD = EVALUATION_DIR / "ese_experiment_comparison.md"

EXPERIMENTS = {
    "Baseline ESE": "ese_baseline_results.json",
    "Multi-signal ESE": "ese_multisignal_results.json",
    "Component coverage": "ese_component_coverage_results.json",
    "Proposition coverage": "ese_proposition_coverage_results.json",
    "Sentence-level ESE": "ese_sentence_level_results.json",
}


def load_json(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def find_metrics(data):
    """Find the most relevant metric dictionary in a result JSON."""
    metric_keys = {
        "accuracy", "precision", "recall",
        "specificity", "f1_score", "balanced_accuracy",
    }

    if isinstance(data, dict):
        if metric_keys.intersection(data.keys()):
            return data

        preferred_keys = [
            "sentence_level_metrics",
            "proposition_level_metrics",
            "component_level_metrics",
            "chunk_level_metrics",
            "metrics",
            "overall_metrics",
            "results",
        ]

        for key in preferred_keys:
            if key in data:
                found = find_metrics(data[key])
                if found:
                    return found

        for value in data.values():
            found = find_metrics(value)
            if found:
                return found

    elif isinstance(data, list):
        for item in data:
            found = find_metrics(item)
            if found:
                return found

    return None


def collect_experiments():
    comparison = {}

    for experiment_name, filename in EXPERIMENTS.items():
        path = EVALUATION_DIR / filename

        if not path.exists():
            comparison[experiment_name] = {
                "status": "unavailable",
                "reason": f"Missing file: {filename}",
            }
            continue

        try:
            data = load_json(path)
            metrics = find_metrics(data)

            comparison[experiment_name] = {
                "status": "available" if metrics else "metrics_not_found",
                "source_file": filename,
                "metrics": metrics,
            }

        except (json.JSONDecodeError, OSError) as error:
            comparison[experiment_name] = {
                "status": "error",
                "reason": str(error),
            }

    return comparison


def generate_markdown(comparison):
    lines = [
        "# NoteWise Evidence Sufficiency Experiment Comparison",
        "",
        "| Experiment | Status | Accuracy | Precision | Recall | F1 | Balanced Accuracy |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]

    for name, result in comparison.items():
        metrics = result.get("metrics") or {}

        def value(key):
            number = metrics.get(key)
            return f"{number:.4f}" if isinstance(number, (int, float)) else "N/A"

        lines.append(
            f"| {name} | {result['status']} | "
            f"{value('accuracy')} | {value('precision')} | "
            f"{value('recall')} | {value('f1_score')} | "
            f"{value('balanced_accuracy')} |"
        )

    lines.extend([
        "",
        "## Interpretation notes",
        "",
        "- Compare metrics only when experiments use compatible evaluation labels.",
        "- Check each source file for its sample size and evaluation method.",
        "- Missing results are reported as unavailable, not as zero.",
        "- Small evaluation datasets do not establish generalization.",
        "- Similarity and NLI confidence scores are not calibrated probabilities.",
        "",
    ])

    return "\n".join(lines)


def main():
    comparison = collect_experiments()

    with open(OUTPUT_JSON, "w", encoding="utf-8") as file:
        json.dump(comparison, file, indent=4, ensure_ascii=False)

    markdown = generate_markdown(comparison)
    OUTPUT_MD.write_text(markdown, encoding="utf-8")

    print(markdown)
    print(f"\nJSON report: {OUTPUT_JSON}")
    print(f"Markdown report: {OUTPUT_MD}")


if __name__ == "__main__":
    main()
