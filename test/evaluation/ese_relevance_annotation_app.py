
from __future__ import annotations

import json
from pathlib import Path

import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[2]
ANNOTATION_FILE = (
    PROJECT_ROOT / "test" / "evaluation" / "ese_relevance_annotations.json"
)

LABELS = ["relevant", "partially_relevant", "irrelevant", "unknown"]

DESCRIPTIONS = {
    "relevant": "Directly addresses and provides useful information for the proposition.",
    "partially_relevant": "Contains some useful information but is incomplete.",
    "irrelevant": "Does not meaningfully address the proposition.",
    "unknown": "Insufficient or ambiguous information to make a reliable judgment.",
}


def load_dataset():
    with ANNOTATION_FILE.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, dict) or not isinstance(data.get("annotations"), list):
        raise ValueError("Unexpected JSON structure. Expected data['annotations'].")

    records = data["annotations"]

    if len(records) != 140:
        st.warning(f"Expected 140 candidates; found {len(records)}.")

    return data, records


def save_dataset(data):
    temp_file = ANNOTATION_FILE.with_suffix(".tmp")

    with temp_file.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2, ensure_ascii=False)

    temp_file.replace(ANNOTATION_FILE)


st.set_page_config(page_title="ESE Relevance Annotation", layout="wide")

st.title("ESE Retrieval Relevance Annotation")
st.caption("Human evaluation of retrieved evidence, independent of NLI scores.")

if "dataset" not in st.session_state:
    try:
        st.session_state.dataset, st.session_state.records = load_dataset()
        st.session_state.current_index = 0
    except Exception as error:
        st.error(f"Could not load dataset: {error}")
        st.stop()

data = st.session_state.dataset
records = st.session_state.records

total = len(records)
completed = sum(r.get("relevance_label") in LABELS for r in records)

st.progress(completed / total if total else 0)
st.write(f"**Progress:** {completed}/{total} completed | {total - completed} remaining")

method_counts = {}
for method in sorted({r.get("method", "unknown") for r in records}):
    method_records = [r for r in records if r.get("method") == method]
    method_counts[method] = sum(r.get("relevance_label") in LABELS for r in method_records)

with st.expander("Progress by retrieval method", expanded=True):
    for method, count in method_counts.items():
        st.write(f"**{method}:** {count}/28")

st.divider()

index = st.session_state.current_index
record = records[index]

st.subheader(f"Candidate {index + 1} of {total}")

st.caption(
    f"Case: {record.get('case_id')} | "
    f"Method: {record.get('method')} | "
    f"Rank: {record.get('rank', 'N/A')} | "
    f"Page: {record.get('page_number', 'N/A')}"
)

st.markdown("### Original question")
st.write(record.get("question") or "No question provided (out-of-domain control).")

st.markdown("### Proposition to evaluate")
st.info(record.get("proposition", "No proposition available."))

evidence = record.get("evidence", {})
if isinstance(evidence, dict):
    evidence_text = evidence.get("text", "")
else:
    evidence_text = record.get("evidence_text", "")

st.markdown("### Retrieved evidence")
st.text_area(
    "Evidence passage (read-only)",
    value=evidence_text,
    height=220,
    disabled=True,
)

st.divider()
st.markdown("### Your relevance judgment")

existing_label = record.get("relevance_label") or ""
existing_reason = record.get("annotation_reason") or ""

label_key = f"label_{index}"
reason_key = f"reason_{index}"

if label_key not in st.session_state:
    st.session_state[label_key] = existing_label

if reason_key not in st.session_state:
    st.session_state[reason_key] = existing_reason

selected_label = st.radio(
    "Select one label",
    options=[""] + LABELS,
    key=label_key,
    format_func=lambda value: "Select a label..." if value == "" else value,
    horizontal=True,
)

if selected_label:
    st.caption(DESCRIPTIONS[selected_label])

reason = st.text_area(
    "Annotation reason",
    key=reason_key,
    height=100,
    placeholder="Briefly explain your judgment.",
)


def save_current():
    label = selected_label
    reason_text = reason

    st.write("DEBUG — Selected label:", repr(label))
    st.write("DEBUG — Saving to:", ANNOTATION_FILE.resolve())

    if label not in LABELS:
        st.error("No valid label selected.")
        return

    data["annotations"][index]["relevance_label"] = label
    data["annotations"][index]["annotation_reason"] = reason_text.strip()

    try:
        save_dataset(data)

        with ANNOTATION_FILE.open("r", encoding="utf-8") as file:
            verification = json.load(file)

        saved_label = verification["annotations"][index]["relevance_label"]

        if saved_label == label:
            st.success(f"Verified! Candidate {index + 1} saved as {label}.")
        else:
            st.error(f"Save verification failed. Found: {saved_label}")

    except Exception as error:
        st.exception(error)


st.divider()

col1, col2, col3 = st.columns(3)

with col1:
    if st.button("Previous", disabled=index == 0, use_container_width=True):
        st.session_state.current_index -= 1
        st.rerun()

with col2:
    if st.button("Save annotation", type="primary", use_container_width=True):
        save_current()

with col3:
    if st.button("Next", disabled=index == total - 1, use_container_width=True):
        if record.get("relevance_label") not in LABELS:
            st.warning("Save this candidate before moving forward.")
        else:
            st.session_state.current_index += 1
            st.rerun()

if st.button("Go to next unannotated candidate"):
    next_index = next(
        (i for i, r in enumerate(records) if r.get("relevance_label") not in LABELS),
        None,
    )

    if next_index is None:
        st.success("All candidates have been annotated.")
    else:
        st.session_state.current_index = next_index
        st.rerun()
