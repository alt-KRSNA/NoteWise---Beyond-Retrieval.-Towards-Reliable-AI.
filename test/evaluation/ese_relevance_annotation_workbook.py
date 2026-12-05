
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EVALUATION_DIR = PROJECT_ROOT / "test" / "evaluation"

JSON_PATH = EVALUATION_DIR / "ese_relevance_annotations.json"
CSV_PATH = EVALUATION_DIR / "ese_relevance_annotation_workbook.csv"

VALID_LABELS = {
    "relevant",
    "partially_relevant",
    "irrelevant",
    "unknown"
}

CSV_FIELDS = [
    "annotation_id",
    "case_id",
    "proposition_index",
    "question",
    "proposition",
    "method",
    "evidence_text",
    "chunk_id",
    "page_number",
    "rank",
    "window_size",
    "relevance_label",
    "annotation_reason"
]


def load_json():
    if not JSON_PATH.exists():
        raise FileNotFoundError(f"File not found: {JSON_PATH}")

    with JSON_PATH.open("r", encoding="utf-8") as file:
        return json.load(file)


def export_csv():
    data = load_json()
    annotations = data.get("annotations", [])

    if not annotations:
        raise ValueError("No annotations found.")

    seen_ids = set()

    with CSV_PATH.open(
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=CSV_FIELDS
        )

        writer.writeheader()

        for item in annotations:
            annotation_id = item.get("annotation_id")

            if not annotation_id or annotation_id in seen_ids:
                raise ValueError(
                    f"Missing or duplicate annotation ID: {annotation_id}"
                )

            seen_ids.add(annotation_id)

            evidence = item.get("evidence", {})

            writer.writerow({
                "annotation_id": annotation_id,
                "case_id": item.get("case_id", ""),
                "proposition_index": item.get("proposition_index", ""),
                "question": item.get("question", ""),
                "proposition": item.get("proposition", ""),
                "method": item.get("method", ""),
                "evidence_text": evidence.get("text", ""),
                "chunk_id": evidence.get("chunk_id", ""),
                "page_number": evidence.get("page_number", ""),
                "rank": evidence.get("rank", ""),
                "window_size": evidence.get("window_size", ""),
                "relevance_label": item.get("relevance_label") or "",
                "annotation_reason": item.get("annotation_reason", "")
            })

    print("=" * 75)
    print("RELEVANCE ANNOTATION CSV EXPORTED")
    print("=" * 75)
    print(f"Candidates: {len(annotations)}")
    print(f"File: {CSV_PATH}")
    print("\nOpen the CSV in Excel and fill in:")
    print("  relevance_label")
    print("  annotation_reason")
    print("\nNLI scores are deliberately excluded from the workbook.")


def import_csv():
    data = load_json()
    annotations = data.get("annotations", [])

    annotation_lookup = {
        item["annotation_id"]: item
        for item in annotations
    }

    if len(annotation_lookup) != len(annotations):
        raise ValueError("Duplicate annotation IDs in JSON.")

    if not CSV_PATH.exists():
        raise FileNotFoundError(f"CSV not found: {CSV_PATH}")

    imported_ids = set()
    updated_count = 0

    with CSV_PATH.open(
        "r",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        reader = csv.DictReader(file)

        required_fields = set(CSV_FIELDS)
        actual_fields = set(reader.fieldnames or [])

        missing_fields = required_fields - actual_fields

        if missing_fields:
            raise ValueError(
                f"CSV is missing columns: {sorted(missing_fields)}"
            )

        for row_number, row in enumerate(reader, start=2):
            annotation_id = (row.get("annotation_id") or "").strip()

            if not annotation_id:
                raise ValueError(
                    f"Missing annotation ID at CSV row {row_number}."
                )

            if annotation_id in imported_ids:
                raise ValueError(
                    f"Duplicate ID in CSV: {annotation_id}"
                )

            imported_ids.add(annotation_id)

            if annotation_id not in annotation_lookup:
                raise ValueError(
                    f"Unknown annotation ID at row {row_number}: "
                    f"{annotation_id}"
                )

            label = (
                row.get("relevance_label") or ""
            ).strip().lower()

            reason = (
                row.get("annotation_reason") or ""
            ).strip()

            if not label:
                continue

            if label not in VALID_LABELS:
                raise ValueError(
                    f"Invalid label '{label}' at row {row_number}. "
                    f"Allowed labels: {sorted(VALID_LABELS)}"
                )

            if not reason:
                raise ValueError(
                    f"Annotation reason is empty at row {row_number}."
                )

            record = annotation_lookup[annotation_id]

            record["relevance_label"] = label
            record["annotation_reason"] = reason

            updated_count += 1

    completed_count = sum(
        item.get("relevance_label") in VALID_LABELS
        for item in annotations
    )

    label_counts = Counter(
        item.get("relevance_label")
        for item in annotations
        if item.get("relevance_label") in VALID_LABELS
    )

    data["annotation_statistics"] = {
        "total_candidates": len(annotations),
        "completed_annotations": completed_count,
        "remaining_annotations": len(annotations) - completed_count,
        "label_distribution": {
            label: label_counts[label]
            for label in sorted(VALID_LABELS)
        }
    }

    with JSON_PATH.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=4, ensure_ascii=False)

    print("=" * 75)
    print("RELEVANCE ANNOTATIONS IMPORTED")
    print("=" * 75)
    print(f"Updated in this import: {updated_count}")
    print(f"Completed: {completed_count}/{len(annotations)}")
    print(f"Remaining: {len(annotations) - completed_count}")

    print("\nLabel distribution:")

    for label in sorted(VALID_LABELS):
        print(f"{label}: {label_counts[label]}")

    print(f"\nUpdated JSON: {JSON_PATH}")


def main():
    parser = argparse.ArgumentParser(
        description="Export and import ESE relevance annotations."
    )

    parser.add_argument(
        "action",
        choices=["export", "import"],
        help="Export JSON annotations to CSV or import CSV labels into JSON."
    )

    args = parser.parse_args()

    if args.action == "export":
        export_csv()
    else:
        import_csv()


if __name__ == "__main__":
    main()
