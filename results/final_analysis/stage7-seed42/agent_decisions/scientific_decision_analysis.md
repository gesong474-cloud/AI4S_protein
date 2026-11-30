# Scientific decision analysis

The logged Agents demonstrated hypothesis-guided experimental search. They used historical observations to select sites, substitutions and local parents before Ridge scored candidates. This establishes a decision-making role for the LLM within the pipeline. The run provides limited evidence about broader scientific reasoning. Ridge still determined the final ordering within the available hypothesis union.

Model-only scored 128,082 remaining variants across rounds. Its 60 selections overlap the Standard LLM in 35 variants (Jaccard 0.412).

| Arm | Scored across rounds | Elite | API calls | Rejected responses | Tokens | Recorded arm time (s) |
|---|---:|---:|---:|---:|---:|---:|
| Standard LLM | 3,258 | 36 | 17 | 8 | 98,029 | 126.5 |
| Knowledge-enhanced LLM | 476 | 27 | 14 | 5 | 147,959 | 169.4 |

The Standard arm cited measured successes while retaining its search around sites 146, 38 and 163. The Knowledge arm retained its main branches and used a new measured parent to create a combination query. Accepted feedback actions were retain or new. The poor Q184P result was available to the next round, whose accepted hypotheses retained the parent search without citing that case directly.

The Standard zero-match branch persisted after its lack of hits appeared in feedback. The total search union filled the budget each round, so per-hypothesis unavailability never triggered an in-round retry. A proposed and matched search with no measured selection remains experimentally unresolved. A measured candidate tests one selection in its background and cannot establish a full hypothesis or a causal interaction.

The actual executable query governs candidate membership. Knowledge Round 1 H3 described a requirement for two exact replacements, while the locked rule required two target sites and any one preferred exact replacement. Its Round 2 combination requested an additional supported change in prose. The executable rule required the two named changes and capped total mutations at four. These discrepancies matter when interpreting why a variant matched.

The study uses one seed, one initial split and three rounds. A fixed-predictor or no-feedback ablation is absent. Pretraining exposure to public GFP information remains possible. The experiment examines variants from a fixed measured library. The adaptive selections provide descriptive comparisons without independent repetitions.

[Hypothesis evolution](hypothesis_evolution_table.csv) · [Utilization and costs](hypothesis_utilization_summary.csv)
