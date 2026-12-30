# Metrics Reference

## Competition Metric: Per-Entity F0.5

The Amazon ML Challenge 2026 uses **per-entity F0.5** as the primary evaluation metric. This metric balances precision and recall with a stronger emphasis on recall (since false negatives are more costly than false positives in entity resolution).

### F0.5 Formula

The F0.5 score is the harmonic mean of precision and recall, weighted toward recall:

$$
F_{0.5} = (1 + 0.25) \times \frac{P \times R}{0.25 \times P + R}
$$

Where:
- **P** = Precision = True Positives / (True Positives + False Positives)
- **R** = Recall = True Positives / (Total True Matches)

### Per-Entity Calculation

The metric is computed **per source1 entity**, then macro-averaged over all entities:

1. **For each S1 entity**:
   - Count true matches: entities in `train_ground_truth.tsv` that match this S1 entity
   - Count predicted matches: entities selected above the probability threshold
   - Compute entity-level precision and recall

2. **Singleton handling**:
   - If an S1 entity has no true matches (singleton), a predicted match of **any kind** counts as 1.0 recall
   - If no predicted match is made, precision for that entity is 0.0

3. **Macro-averaging**:
   - F0.5 is computed for each S1 entity
   - The final score is the mean across all S1 entities
   - This gives equal weight to each entity, regardless of how many true matches it has

### Pooled F0.5

The pooled F0.5 combines precision and recall globally:

$$
F_{0.5}^{pooled} = 1.25 \times \frac{P_{pooled} \times R_{pooled}}{0.25 \times P_{pooled} + R_{pooled}}
$$

Where:
- $P_{pooled} = \frac{\sum \text{TP}}{\sum \text{TP} + \sum \text{FP}}$
- $R_{pooled} = \frac{\sum \text{TP}}{\sum \text{Total True Matches}}$

**Important**: The per-entity F0.5 and pooled F0.5 are **distinct metrics** and should not be confused or described as equivalent.

### Recall@K

Recall@K measures what fraction of true matches for each S1 entity are captured within the top-K candidates:

$$
\text{Recall@K} = \frac{\text{Number of true links in top-K candidates}}{\text{Total true links}}
$$

Reported at K = 17, 25, 50, 100, 200, 500 for the Amazon ML Challenge.

### Precision at Different Thresholds

The threshold sweep reports precision and recall at various probability thresholds (0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9). The best threshold is selected based on per-entity F0.5 on the validation split.

### Example Results Interpretation

From the project README:

| Model | Entity F0.5 | Precision | Recall |
|---|---|---|---|
| Baseline (20 features) | 0.855 ± ... | 0.948 | 0.756 |
| + House-number features | 0.884 ± 0.001 | 0.973 | 0.780 |

**Key observations**:
- House-number features improved F0.5 by ~0.029 (3.4% relative improvement)
- Precision improved from 0.948 to 0.973 (+2.6%)
- Recall improved from 0.756 to 0.780 (+3.2%)
- The improvement is not just a threshold trade-off (both P and R increased)

### Important Disclosures

1. **No leaderboard score**: The competition is closed; these are validation-only results
2. **Small validation set**: 3,000 S1 entities from 50k training sample; differences under ~0.5 points are noise
3. **House-number model**: Never scored on test set; submitted model uses baseline (20 features only)
4. **Threshold tuning**: The submitted threshold t=0.8 was tuned on a pooled metric; per-entity metric 0.7 scores ~0.9 points higher
5. **France untested**: Test set contains a third country absent from training data