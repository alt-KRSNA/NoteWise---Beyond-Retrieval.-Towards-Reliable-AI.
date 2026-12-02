# NoteWise Evidence Sufficiency Experiment Comparison

| Experiment | Status | Accuracy | Precision | Recall | F1 | Balanced Accuracy |
|---|---|---:|---:|---:|---:|---:|
| Baseline ESE | available | N/A | 0.8000 | 0.5714 | N/A | 0.7302 |
| Multi-signal ESE | available | N/A | 0.7778 | 1.0000 | N/A | 0.8889 |
| Component coverage | available | 0.6071 | 1.0000 | 0.3125 | N/A | N/A |
| Proposition coverage | available | 0.6786 | 1.0000 | 0.4375 | N/A | 0.7188 |
| Sentence-level ESE | available | 0.6786 | 0.7333 | 0.6875 | 0.7097 | 0.6771 |

## Interpretation notes

- Compare metrics only when experiments use compatible evaluation labels.
- Check each source file for its sample size and evaluation method.
- Missing results are reported as unavailable, not as zero.
- Small evaluation datasets do not establish generalization.
- Similarity and NLI confidence scores are not calibrated probabilities.
