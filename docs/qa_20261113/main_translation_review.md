# English main-text translation review

Read-only source-to-translation check completed against the current Chinese main text. No numerical omission, reversed metric direction, source/target role reversal, or missing material evidence boundary was found. References, labels and internal reference sequences are unchanged.

The latest figure topology is retained: Figure 1 is one whole schematic, Figure 2 has a--d, and Supplementary Figures S1--S5 have 25 lettered panels, giving 29 lettered panels in total. No old Figure S6 reference remains (Table S6 remains valid).

The following are minimal corrections or clarifications. They do not change data, results or paragraph structure.

## T1 (minor-correction), English main line 169

- Current: first-hit rate (Hit@1)
- Suggested: first-rank hit rate (Hit@1)
- Reason: 首位命中率 specifically means hit at rank 1. The SI already uses first-rank hit rate; first-hit rate is less precise.

## T2 (clarify-axis), English main line 137

- Current: Text changes across drugs therefore shared a strong common component, whereas response differences across contexts varied more by drug.
- Suggested: Cross-context text changes therefore shared a strong common component across drugs, whereas response differences across contexts varied more by drug.
- Reason: The measured vector change is between cell contexts for each drug, not a difference between drugs. Explicitly naming the context axis preserves the central decomposition.

## T3 (minor-correction), English main line 141

- Current: than the mean of length-matched mismatched descriptions.
- Suggested: than the mean scores obtained with length-matched mismatched descriptions.
- Reason: Chinese compares performance scores with the mismatch mean, not descriptions themselves.

## T4 (clarify-scope), English main line 135

- Current: For each drug, we calculated cross-cell-line differences in text vectors and measured responses over 2,099 shared genes, then subtracted the mean difference across drugs to remove the shared context shift.
- Suggested: For each drug, we calculated cross-cell-line differences in text vectors and, separately, in measured responses over 2,099 shared genes, then subtracted the mean difference across drugs to remove the shared context shift.
- Reason: The 2,099-gene restriction applies to measured responses. The small insertion avoids attaching the gene-space restriction to text vectors.

## T5 (optional-evidence-boundary), English main line 98

- Current: their retention of condition information, correspondence with measured responses and predictive utility have not been evaluated together.
- Suggested: their retention of condition information, correspondence with measured responses and predictive utility still lack a unified evaluation.
- Reason: 尚缺乏统一评价 is a lack-of-unified-evaluation statement. The proposed wording avoids the stronger categorical claim that no previous joint evaluation exists.

All headline values and denominators checked are listed in the accompanying JSON. No files in the manuscript package were edited.
