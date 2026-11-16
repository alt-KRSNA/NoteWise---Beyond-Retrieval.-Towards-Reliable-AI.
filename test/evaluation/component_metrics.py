
import json
from pathlib import Path


BASE_DIR = Path(__file__).parent

ANNOTATIONS_PATH = BASE_DIR / "component_annotations.json"


def compute_component_metrics(annotations):
    """
    Calculate evidence coverage using human component annotations.

    Coverage measures how many requested question components
    are supported by the retrieved evidence.

    This is a coverage metric, not an ESE prediction accuracy metric.
    """

    if not isinstance(annotations, dict):
        raise ValueError("Annotations must be a dictionary.")

    cases = annotations.get("cases")

    if not isinstance(cases, dict) or not cases:
        raise ValueError("At least one annotated case is required.")

    total_components = 0
    supported_components = 0
    per_case = {}

    for case_id, case in cases.items():

        components = case.get("components")

        if not isinstance(components, list) or not components:
            raise ValueError(
                f"Case {case_id} must contain at least one component."
            )

        case_supported = 0

        for component in components:
            status = component.get("status")

            if status not in {"supported", "unsupported"}:
                raise ValueError(
                    f"Invalid component status in case {case_id}: {status}"
                )

            total_components += 1

            if status == "supported":
                supported_components += 1
                case_supported += 1

        case_total = len(components)

        per_case[case_id] = {
            "total_components": case_total,
            "supported_components": case_supported,
            "unsupported_components": case_total - case_supported,
            "coverage": case_supported / case_total,
        }

    total_cases = len(per_case)

    macro_coverage = sum(
        case["coverage"] for case in per_case.values()
    ) / total_cases

    micro_coverage = supported_components / total_components

    return {
        "total_cases": total_cases,
        "total_components": total_components,
        "supported_components": supported_components,
        "unsupported_components": (
            total_components - supported_components
        ),
        "micro_coverage": micro_coverage,
        "macro_coverage": macro_coverage,
        "per_case": per_case,
    }


def calculate_component_metrics():
    with ANNOTATIONS_PATH.open("r", encoding="utf-8") as file:
        annotations = json.load(file)

    metrics = compute_component_metrics(annotations)

    print("\n" + "=" * 60)
    print("NOTEWISE — COMPONENT-LEVEL EVIDENCE COVERAGE")
    print("=" * 60)

    print(f"Annotated cases:          {metrics['total_cases']}")
    print(f"Total components:         {metrics['total_components']}")
    print(f"Supported components:     {metrics['supported_components']}")
    print(f"Unsupported components:   {metrics['unsupported_components']}")

    print(
        f"\nMicro coverage:           "
        f"{metrics['micro_coverage']:.2%}"
    )

    print(
        f"Macro coverage:           "
        f"{metrics['macro_coverage']:.2%}"
    )

    print("\nPer-case coverage:")

    for case_id, case in metrics["per_case"].items():
        print(
            f"Case {case_id}: "
            f"{case['supported_components']}/"
            f"{case['total_components']} "
            f"({case['coverage']:.2%})"
        )

    print("=" * 60)


if __name__ == "__main__":
    calculate_component_metrics()
