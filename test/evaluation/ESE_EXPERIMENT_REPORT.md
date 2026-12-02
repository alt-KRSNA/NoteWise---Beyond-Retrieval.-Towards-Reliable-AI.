
# NoteWise — Evidence Sufficiency Experiment Report

## 1. Objective

The objective of the Evidence Sufficiency Evaluation (ESE) research is to investigate whether retrieved passages contain sufficient evidence to support a proposed answer or factual proposition.

The evaluation explores multiple evidence representations and signals rather than relying exclusively on semantic similarity.

## 2. Evaluation approaches

### 2.1 Retrieval similarity baseline

Uses retrieved passage similarity scores to investigate whether relevant evidence is present near the top of the retrieval results.

Similarity scores are treated as ranking signals, not probabilities of factual support.

### 2.2 Multi-signal analysis

Investigates retrieval signals such as:

- Top-ranked similarity.
- Mean similarity.
- Score differences.
- Score distribution.

The purpose is to understand whether combining retrieval signals improves evidence identification.

### 2.3 Component-based evaluation

Breaks a question into smaller information components.

Each component is annotated as supported or unsupported based on the retrieved evidence.

### 2.4 Proposition-based evaluation

Converts components into explicit declarative propositions.

An NLI model evaluates the relationship between retrieved evidence and each proposition.

The experiment measures whether proposition-based hypotheses provide a more useful representation than broad component labels.

### 2.5 Sentence-level evaluation

Investigates whether smaller evidence passages improve NLI-based evidence assessment.

Three passage configurations are evaluated:

- Individual sentences.
- Two consecutive sentences.
- Three consecutive sentences.

The best entailment score is independently selected for each configuration.

## 3. Evaluation metrics

The experiments use:

- True Positive (TP)
- True Negative (TN)
- False Positive (FP)
- False Negative (FN)
- Accuracy
- Precision
- Recall
- Specificity
- F1-score
- Balanced Accuracy

Balanced accuracy is particularly useful when supported and unsupported examples are not equally distributed.

## 4. Important experimental findings

Previous experiments identified several issues:

1. Long retrieved chunks can contain relevant information surrounded by unrelated text.
2. Broad component descriptions can produce weak NLI hypotheses.
3. More precise propositions can improve the relationship between evidence and hypothesis.
4. Sentence-level passages can recover evidence missed by full-chunk evaluation.
5. A high entailment score can still occur for an unrelated passage.
6. PDF sentence segmentation can affect the quality of generated evidence windows.

These observations motivate the use of focused evidence passages and explicit propositions.

## 5. Interpretation requirements

A higher F1-score alone does not establish that an approach is universally better.

Results must be interpreted alongside:

- False-positive counts.
- False-negative counts.
- Dataset size.
- Annotation quality.
- Evidence relevance.
- Passage segmentation quality.

The current experiments are exploratory and use a small annotated dataset.

## 6. Limitations

- The annotation dataset is small.
- Some propositions may contain details not explicitly stated in the source.
- PDF extraction can introduce formatting and segmentation errors.
- NLI scores are not calibrated probabilities.
- Maximum-score selection can select an unrelated passage.
- Thresholds evaluated on the same dataset are not independent validation.
- Results from one source document may not generalize to other document types.

## 7. Future improvements

Potential improvements include:

1. Larger and more diverse annotated datasets.
2. Independent held-out evaluation.
3. Evidence relevance verification.
4. Better sentence boundary detection.
5. Query-aware evidence selection.
6. Calibration of NLI confidence.
7. Evaluation across multiple documents and domains.

## 8. Conclusion

Evidence sufficiency is not equivalent to retrieval similarity.

A reliable system must evaluate whether the retrieved information actually supports the claims being generated.

The ESE experiments provide a foundation for developing a more evidence-aware generation pipeline in NoteWise.
