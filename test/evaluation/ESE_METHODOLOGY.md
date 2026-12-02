
# NoteWise — Evidence Sufficiency Evaluation Methodology

## 1. Research question

How effectively can a system determine whether retrieved document evidence supports a factual proposition?

## 2. Dataset

The current experimental dataset contains 16 annotated question cases and 28 proposition-level annotations.

Each proposition contains:

- Proposition text.
- Expected support label.
- Associated question and case identifier.

The expected support label is a human annotation and is used as the reference during evaluation.

## 3. Evidence source

The evaluation uses retrieved chunks stored in:

`evidence_evaluation_results.json`

Each retrieved chunk may contain:

- Chunk identifier.
- Page number.
- Extracted text.
- Retrieval rank.

The experiment evaluates evidence from the retrieved chunks rather than searching the entire source document again.

## 4. NLI model

The current NLI model is:

`cross-encoder/nli-deberta-v3-base`

The model evaluates:

- Premise: retrieved evidence.
- Hypothesis: proposition being evaluated.

The output contains three class scores:

- Entailment.
- Contradiction.
- Neutral.

These are model confidence scores and should not be interpreted as calibrated probabilities.

## 5. Classification

The default experimental threshold is 0.70.

Classification rules:

1. Entailment score at or above the threshold: supported.
2. Otherwise, contradiction score at or above the threshold: contradicted.
3. Otherwise: not supported.

The supported/unsupported binary metrics treat both contradicted and not-supported predictions as unsupported.

## 6. Passage configurations

### Full chunk

The entire retrieved chunk is supplied as the premise.

### One-sentence window

Each extracted sentence is evaluated independently.

### Two-sentence window

Every pair of consecutive sentences is combined into one premise.

### Three-sentence window

Every group of three consecutive sentences is combined into one premise.

Windows are generated independently within each retrieved chunk. They do not cross chunk boundaries.

## 7. Selection strategy

For each proposition:

- Evaluate every available full chunk.
- Generate sentence and multi-sentence windows.
- Evaluate each generated passage.
- Select the highest entailment score for the full sentence-level result.
- Select the highest entailment score independently for each window size.

This is a maximum-score selection strategy, not a learned evidence-ranking model.

## 8. Metrics

For each evaluation configuration:

**Precision**

TP / (TP + FP)

**Recall**

TP / (TP + FN)

**Specificity**

TN / (TN + FP)

**F1-score**

2 × Precision × Recall / (Precision + Recall)

**Accuracy**

(TP + TN) / Total

**Balanced Accuracy**

(Recall + Specificity) / 2

## 9. Reproduction

Activate the project virtual environment and run:

```powershell
python test/evaluation/ese_sentence_level.py
```

For threshold sensitivity analysis:

```powershell
python test/evaluation/ese_threshold_analysis.py
```

For experiment comparison:

```powershell
python test/evaluation/ese_experiment_comparison.py
```

For error analysis:

```powershell
python test/evaluation/ese_error_analysis.py
```

Run regression tests:

```powershell
python -m pytest test/evaluation/test_ese_sentence_level.py -v
```

## 10. Reproducibility and limitations

The input annotations, retrieval results, NLI model version, threshold, and evaluation script should be preserved.

Changing the threshold does not require rerunning NLI inference when the relevant scores are already stored.

However, changing passage generation, proposition wording, retrieval results, or model version requires a new evaluation run.

The current dataset is small and exploratory. Threshold selection and model comparisons on the same annotations can overestimate performance.

A separate held-out dataset is required for stronger generalization claims.
