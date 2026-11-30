# Figure captions

All eight figures are 300 DPI PNGs generated from the saved Stage 6 experiment and the allowed reference inputs.

## Figure 1 · Reference and representative mutant sequences

The 238-residue FASTA and five measured representative sequences are aligned at the union of their substituted sites. Positions are 1-based. Boxes mark changed residues. The complete sequences and alignment are in the sequence folder. V163A:S175R appears once in the panel and twice in the method-attributed sequence table.

[Figure 1](figures/figure_1_representative_sequences.png)

## Figure 2 · Comparative optimization performance

Twenty observations per method and round. Cumulative best includes the 3,000-variant initial history. Cumulative elite counts include only newly observed variants. Guided methods achieved their highest scores in round 1, followed by a plateau.

[Figure 2](figures/figure_2_optimization_performance.png)

## Figure 3 · Experimental fitness distribution

Boxplots and deterministically jittered points show all 60 observations per method. Horizontal lines use the locked high, elite and initial-best thresholds. The low knowledge-arm Q184P observation remains visible.

[Figure 3](figures/figure_3_experimental_fitness.png)

## Figure 4 · Mutation frequency and background enrichment

Panel A plots variants carrying a mutation at each of 238 positions, divided by 60 for each method. Panel B displays supported sites selected by exact-count-adjusted enrichment. Dashes indicate matching expectations from 42,714 unlabeled pool variants weighted by method mutation counts. Panel C compares mean measured fitness for eight common exact substitutions, with marker area rising with the number of observations. Multiple backgrounds contribute to a point. Adjusted enrichment was 43.4× at Standard site 163 and 31.2× at Knowledge site 184.

[Figure 4](figures/figure_4_mutation_positions_enrichment.png)

## Figure 5 · Single, double and multiple mutation performance

A single is one substitution, a double is two, and multiple is three or more. Counts are out of 60 per method. Zero-count groups have no fitness or hit-rate points. Crosses mark groups with fewer than five observations. The Knowledge arm chose 37 doubles, versus 16 for Standard. Counts reflect each method's selection strategy.

[Figure 5](figures/figure_5_mutation_complexity.png)

## Figure 6 · Physicochemical profiles

Stage 5 residue data and Biopython BLOSUM62 annotate the same 240 records. Circles give equal weight to variants after within-variant averaging. Squares give equal weight to substitution events. BLOSUM62 reports substitution log odds. Relative to Standard, Knowledge had fewer substitutions per variant (2.48 versus 3.15) and lower mean variant-weighted BLOSUM62 (0.113 versus 0.251).

[Figure 6](figures/figure_6_physicochemical_comparison.png)

## Figure 7 · Hypothesis and feedback evolution

Three accepted hypotheses per Agent per round. Edges follow the recorded previous hypothesis IDs. Outlined states have zero measured nominations. Standard retained its main route, and Knowledge introduced a combination based on a new measured parent. Hypothesis nominations can have overlapping attribution.

[Figure 7](figures/figure_7_hypothesis_evolution.png)

## Figure 8 · Representative success and failure cases

Seven method-specific measurements cover the four focal variants and two feedback-derived combinations. Open circles are pre-measurement Ridge predictions and filled diamonds are observed DMS scores. The shared V163A:S175R discovery appears in both arms. Q184P shows the largest recorded overprediction.

[Figure 8](figures/figure_8_success_and_failure.png)
