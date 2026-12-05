
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import streamlit as st


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

ANNOTATION_FILE = (
    PROJECT_ROOT
    / "test"
    / "evaluation"
    / "ese_relevance_annotations.json"
)

LABELS = [
    "relevant",
    "partially_relevant",
    "irrelevant",
    "unknown",
]

LABEL_DESCRIPTIONS = {
    "relevant": "The evidence directly supports or addresses the proposition.",
    "partially_relevant": "The evidence provides some relevant information, but is incomplete.",
    "irrelevant": "The evidence does not meaningfully address the proposition.",
    "unknown": "There is not enough information to make a reliable judgment.",
}


# ============================================================
# JSON STRUCTURE HELPERS
# ============================================================

def find_annotation_list(
    obj: Any,
    path: tuple = (),
) -> tuple[list, tuple] | None:
    """
    Find the list containing annotation records.

    Supports a root list or a nested list inside a dictionary.
    """

    if isinstance(obj, list):
        if obj and all(
            isinstance(item, dict) and "annotation_id" in item
            for item in obj
        ):
            return obj, path

        for index, value in enumerate(obj):
            result = find_annotation_list(value, path + (index,))
            if result:
                return result

    elif isinstance(obj, dict):
        for key, value in obj.items():
            result = find_annotation_list(value, path + (key,))
            if result:
                return result

    return None


def get_at_path(obj: Any, path: tuple) -> Any:
    current = obj

    for part in path:
        current = current[part]

    return current


def load_dataset() -> tuple[Any, list, tuple]:
    if not ANNOTATION_FILE.exists():
        raise FileNotFoundError(
            f"Annotation dataset not found: {ANNOTATION_FILE}"
        )

    with ANNOTATION_FILE.open("r", encoding="utf-8") as file:
        data = json.load(file)

    result = find_annotation_list(data)

    if result is None:
        raise ValueError(
            "Could not find a list of annotation records "
            "containing annotation_id."
        )

    records, records_path = result

    if not records:
        raise ValueError("The annotation dataset is empty.")

    return data, records, records_path


def save_dataset() -> None:
    """Save annotations atomically to prevent partial JSON writes."""

    temp_file = ANNOTATION_FILE.with_suffix(".tmp")

    with temp_file.open("w", encoding="utf-8") as file:
        json.dump(
            st.session_state.dataset,
            file,
            indent=2,
            ensure_ascii=False,
        )

    temp_file.replace(ANNOTATION_FILE)


# ============================================================
# ANNOTATION HELPERS
# ============================================================

def get_widget_keys(index: int) -> tuple[str, str]:
    return f"label_{index}", f"reason_{index}"


def save_annotation(index: int) -> None:
    """Copy current widget values into the dataset and save."""

    record = st.session_state.records[index]
    label_key, reason_key = get_widget_keys(index)

    label = st.session_state.get(label_key, "")
    reason = st.session_state.get(reason_key, "")

    record["relevance_label"] = label if label else None
    record["annotation_reason"] = reason.strip()

    save_dataset()


def initialize_widget_state(index: int) -> None:
    record = st.session_state.records[index]
    label_key, reason_key = get_widget_keys(index)

    if label_key not in st.session_state:
        current_label = record.get("relevance_label") or ""

        st.session_state[label_key] = (
            current_label if current_label in LABELS else ""
        )

    if reason_key not in st.session_state:
        st.session_state[reason_key] = (
            record.get("annotation_reason") or ""
        )


def is_completed(record: dict) -> bool:
    label = record.get("relevance_label")
    return label in LABELS


# ============================================================
# STREAMLIT PAGE
# ============================================================

st.set_page_config(
    page_title="ESE Relevance Annotation",
    page_icon="",
    layout="wide",
)

st.title("ESE Retrieval Relevance Annotation")
st.caption(
    "Human evaluation of retrieved evidence for Evidence Sufficiency Evaluation."
)

st.info(
    "Judge relevance using the question, proposition, and evidence text. "
    "Do not use model confidence scores or NLI scores when assigning labels."
)


# ============================================================
# LOAD DATASET ONCE PER SESSION
# ============================================================

if "dataset" not in st.session_state:
    try:
        dataset, records, records_path = load_dataset()

        st.session_state.dataset = dataset
        st.session_state.records = records
        st.session_state.records_path = records_path
        st.session_state.current_index = 0

    except Exception as error:
        st.error(f"Could not load annotations: {error}")
        st.stop()


records = st.session_state.records
total = len(records)


# ============================================================
# PROGRESS
# ============================================================

completed = sum(is_completed(record) for record in records)
remaining = total - completed

st.subheader("Annotation progress")

col1, col2, col3 = st.columns(3)

col1.metric("Total candidates", total)
col2.metric("Completed", completed)
col3.metric("Remaining", remaining)

st.progress(completed / total if total else 0)

method_counts = {}

for record in records:
    method = record.get("method", "unknown")
    method_counts.setdefault(method, {"completed": 0, "total": 0})

    method_counts[method]["total"] += 1

    if is_completed(record):
        method_counts[method]["completed"] += 1

with st.expander("Progress by retrieval method", expanded=False):
    for method, counts in method_counts.items():
        st.write(
            f"**{method}**: "
            f"{counts['completed']}/{counts['total']}"
        )


# ============================================================
# FILTERS
# ============================================================

st.divider()
st.subheader("Find candidates")

methods = ["All methods"] + sorted(
    {record.get("method", "unknown") for record in records}
)

selected_method = st.selectbox(
    "Retrieval method",
    methods,
)

status_filter = st.selectbox(
    "Annotation status",
    [
        "All candidates",
        "Unannotated only",
        "Annotated only",
    ],
)

filtered_indices = []

for index, record in enumerate(records):

    if (
        selected_method != "All methods"
        and record.get("method") != selected_method
    ):
        continue

    completed_record = is_completed(record)

    if status_filter == "Unannotated only" and completed_record:
        continue

    if status_filter == "Annotated only" and not completed_record:
        continue

    filtered_indices.append(index)


if not filtered_indices:
    st.warning("No candidates match the selected filters.")
    st.stop()


# ============================================================
# CURRENT CANDIDATE
# ============================================================

if st.session_state.current_index not in filtered_indices:
    st.session_state.current_index = filtered_indices[0]

current_index = st.session_state.current_index
record = records[current_index]

initialize_widget_state(current_index)

label_key, reason_key = get_widget_keys(current_index)

position = filtered_indices.index(current_index)

st.divider()

st.subheader(
    f"Candidate {position + 1} of {len(filtered_indices)}"
)

st.caption(
    f"Annotation ID: {record.get('annotation_id', 'N/A')} "
    f"| Case: {record.get('case_id', 'N/A')} "
    f"| Method: {record.get('method', 'N/A')}"
)

if is_completed(record):
    st.success("This candidate has been annotated.")
else:
    st.warning("This candidate still needs an annotation.")


# ============================================================
# QUESTION AND PROPOSITION
# ============================================================

st.markdown("### Question")

question = record.get("question") or "No question provided for this candidate."

st.write(question)

st.markdown("### Proposition")

st.write(
    record.get("proposition", "No proposition available.")
)


# ============================================================
# EVIDENCE
# ============================================================

st.markdown("### Retrieved evidence")

evidence = record.get("evidence_text") or "No evidence text available."

st.text_area(
    "Evidence passage",
    value=evidence,
    height=240,
    disabled=True,
    key=f"evidence_{current_index}",
)

metadata_col1, metadata_col2, metadata_col3 = st.columns(3)

metadata_col1.caption(
    f"Chunk ID: {record.get('chunk_id', 'N/A')}"
)

metadata_col2.caption(
    f"Page: {record.get('page_number', 'N/A')}"
)

metadata_col3.caption(
    f"Rank: {record.get('rank', 'N/A')}"
)


# ============================================================
# RELEVANCE LABEL
# ============================================================

st.markdown("### Your relevance judgment")

st.radio(
    "Select one label",
    options=[""] + LABELS,
    key=label_key,
    format_func=lambda value: (
        "Select a label..." if value == "" else value
    ),
    horizontal=True,
    on_change=save_annotation,
    args=(current_index,),
)

selected_label = st.session_state.get(label_key, "")

if selected_label:
    st.caption(LABEL_DESCRIPTIONS[selected_label])


# ============================================================
# ANNOTATION REASON
# ============================================================

st.markdown("### Annotation reason")

st.text_area(
    "Explain your decision briefly",
    key=reason_key,
    height=100,
    placeholder="Explain why this evidence is relevant, partially relevant, or irrelevant.",
    on_change=save_annotation,
    args=(current_index,),
)


# ============================================================
# SAVE AND NAVIGATION
# ============================================================

def save_current_candidate() -> None:
    save_annotation(st.session_state.current_index)


st.divider()

nav_col1, nav_col2, nav_col3 = st.columns([1, 2, 1])

with nav_col1:
    if st.button(
        "Previous",
        disabled=(position == 0),
        use_container_width=True,
    ):
        save_current_candidate()
        st.session_state.current_index = filtered_indices[position - 1]
        st.rerun()

with nav_col2:
    if st.button(
        "Save annotation",
        type="primary",
        use_container_width=True,
    ):
        save_current_candidate()
        st.success("Annotation saved successfully.")

with nav_col3:
    if st.button(
        "Next",
        disabled=(position == len(filtered_indices) - 1),
        use_container_width=True,
    ):
        save_current_candidate()
        st.session_state.current_index = filtered_indices[position + 1]
        st.rerun()


# ============================================================
# QUICK NAVIGATION
# ============================================================

st.divider()

if st.button("Go to next unannotated candidate", use_container_width=True):

    save_current_candidate()

    next_unannotated = next(
        (
            index
            for index in filtered_indices
            if index > current_index and not is_completed(records[index])
        ),
        None,
    )

    if next_unannotated is None:
        next_unannotated = next(
            (
                index
                for index in filtered_indices
                if not is_completed(records[index])
            ),
            None,
        )

    if next_unannotated is not None:
        st.session_state.current_index = next_unannotated
        st.rerun()
    else:
        st.success("All candidates in this filter have been annotated.")


# ============================================================
# FINAL STATUS
# ============================================================

st.divider()

if remaining == 0:
    st.success(
        "All 140 candidates have been annotated. "
        "You can now run the relevance evaluator."
    )
else:
    st.caption(
        f"{remaining} annotations remaining. "
        "Your saved annotations are stored in the JSON dataset."
    )

st.caption(f"Dataset: {ANNOTATION_FILE}")
