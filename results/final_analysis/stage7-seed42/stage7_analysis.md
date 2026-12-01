# Stage 7 analysis of virtual GFP evolution

The independent archive audit reconciled 240 saved observations against the 12 locked lists and Oracle receipts. 198 distinct sequences were observed across methods. Each method contributed 60 measurements. The analysis used only already disclosed measurements and unlabeled sequences.

Initial best was `T62A:K131E:N170D` at 4.0308440072400025. High and elite cutoffs were 2.5 and 3.7646905000624997, respectively. The FASTA reference has no fitness value.

The existing Stage 3 held-out summary for the locked Ridge reports Spearman 0.8082, Pearson 0.7829, and RMSE 0.6568 on 5,000 rows. Stage 7 imports these aggregate values for report context. The original model selection and test evaluation remain fixed.

## Four-method comparison

| Method | New mean | New maximum | Cumulative best | High hits | Elite hits | Above initial |
|---|---:|---:|---:|---:|---:|---:|
| Random | 2.4970 | 3.8730 | 4.0308 | 31/60 | 6/60 | 0 |
| Model-only | 3.7411 | 4.1079 | 4.1079 | 60/60 | 27/60 | 1 |
| Standard LLM | 3.7818 | 4.1079 | 4.1079 | 60/60 | 36/60 | 1 |
| Knowledge-enhanced LLM | 3.7138 | 4.0968 | 4.0968 | 59/60 | 27/60 | 2 |

All four methods reached their cumulative-best plateau by round 1, with the Random arm retaining the initial best. The Standard Agent had the highest new mean and elite count. Knowledge found two variants above the initial best and had lower average and elite discovery than Standard. The results retain all failed predictions.

## Mutation sites and complexity

Frequencies count each variant once per site. Substitution-event frequencies divide by all replacements within a group. Adjusted enrichment divides the observed frequency by the background expectation weighted by the method's exact mutation-count distribution. Backgrounds with fewer than 20 supporting variants are flagged. Report highlights require at least three recommendations and an adjusted ratio above one.

| Method | Most frequent sites (count / 60) | Leading supported adjusted sites (fold) | Single / double / multiple |
|---|---|---|---:|
| Random | 158 (6), 99 (5), 149 (5) | 178 (4.7×), 112 (3.6×), 158 (3.0×) | 4 / 9 / 47 |
| Model-only | 163 (32), 153 (13), 214 (9) | 163 (24.6×), 37 (17.3×), 32 (7.5×) | 0 / 6 / 54 |
| Standard LLM | 163 (47), 146 (10), 153 (10) | 163 (43.4×), 38 (7.7×), 146 (6.5×) | 0 / 16 / 44 |
| Knowledge-enhanced LLM | 184 (23), 158 (20), 163 (16) | 184 (31.2×), 163 (19.0×), 158 (14.8×) | 3 / 37 / 20 |

Targeted sites, supported enrichment and independently measured replacements are recorded separately. The matched initial contrasts control exact mutation count and remain observational. Reported site means describe whole sequences, and grouped complexity comparisons contain sparse strata and selection bias. An isolated site mechanism or a causal advantage of mutation complexity is outside these measurements.

## Knowledge, chemistry and diversity

| Method | Mean count | Variant-weighted BLOSUM62 | Event-weighted BLOSUM62 | Event polarity change | Mean Hamming distance |
|---|---:|---:|---:|---:|---:|
| Random | 4.12 | -0.137 | -0.223 | 36.8% | 8.105 |
| Model-only | 3.72 | 0.212 | 0.233 | 30.0% | 6.605 |
| Standard LLM | 3.15 | 0.251 | 0.238 | 28.0% | 4.910 |
| Knowledge-enhanced LLM | 2.48 | 0.113 | 0.121 | 36.2% | 4.281 |

The Knowledge arm examined a narrower region of the candidate library and introduced a distinct high-scoring local branch. Separate equal-variant and equal-event summaries show how mutational burden changes the weighting. Neither BLOSUM62 nor polarity changes establish GFP functional effects. [Elite and non-elite property comparison](tables/elite_property_comparison.csv)

## Follow-up experiments and improvements

- Return per-hypothesis candidate availability even when the union fills the experimental budget. Require a revised query or a recorded decision to pause each unavailable branch.
- Test budget allocation per hypothesis and uncertainty-aware ranking. Reserve evaluations for informative failures and independent background combinations with predeclared criteria.
- Add structure or conservation only with documented provenance and check it against individual substitutions and matched observations.
- Use several independently seeded paired runs, a fixed-predictor baseline, and a no-feedback ablation. Report repeats at the run level.
- A laboratory adapter could replace Oracle receipts with variant IDs, barcodes, QC state, assay metadata and measured values. Keep recommendation hashes and asynchronous result reconciliation at the interface.

## Artifact index

- [All methods and rounds in original Top-20 order](tables/top20_recommendations_all_methods.csv)
- [Representative sequence alignment](sequences/representative_sequence_alignment.txt)
- [Prioritized site and substitution evidence](tables/prioritized_site_evidence.csv) · [Exact replacement evidence](tables/prioritized_substitution_evidence.csv)
- [Complete case studies](case_studies/case_studies.md) · [Scientific decision analysis](agent_decisions/scientific_decision_analysis.md)
- [Figure captions](figure_captions.md) · [Assessment checklist](assessment_requirements_checklist.md) · [References and tool disclosure](reference_sources.md)
