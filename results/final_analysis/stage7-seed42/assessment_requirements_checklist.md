# Original assessment checklist

The supplied assessment document was consulted as a reference. Stage 7 delivers analysis of the saved formal run and report materials.

| Assessment requirement | Stage 7 evidence | Status |
|---|---|---|
| §2(6)a Show Top-k in every round | [12 locked Top-20 groups in one table](tables/top20_recommendations_all_methods.csv) | Complete |
| §2(6)b Analyze key-site concentration | [238 positions](tables/position_frequency_all_methods.csv), [adjusted enrichment](tables/mutation_count_adjusted_enrichment.csv), [prioritized site evidence](tables/prioritized_site_evidence.csv) | Complete as a descriptive analysis |
| §2(6)c Compare four methods | [Method summary](tables/method_performance_summary.csv), [pairwise comparison](tables/pairwise_method_comparison.csv) | Complete |
| §2(6)d Analyze successes and failures | [Six cases](case_studies/case_studies.md) | Complete |
| §2(6)e Scientist-like reasoning versus model use | [Decision analysis](agent_decisions/scientific_decision_analysis.md) | Complete |
| §3 Results presentation | [Reference and mutant sequences](sequences/representative_sequences.fasta), [fitness curves and captions](figure_captions.md), [decision log table](agent_decisions/hypothesis_evolution_table.csv) | Complete |
| §5 Single, double and multiple mutation bonus | [Complexity and fitness](tables/mutation_complexity_summary.csv) | Complete |
| §3 Source and AI-use disclosure | [Reference and tool disclosure](reference_sources.md) | Prepared for PDF |
| §3 Small-scale reproducibility | Run `python src/run_demo.py` for four methods over three rounds using synthetic labels and Mock. The optional `--dataset gfp` uses already disclosed GFP scores. | Standalone Stage 8 CLI available |
| §3 Final PDF | The 3–5 page document covering background, dataset, predictor, Agent, knowledge, results, failures and future directions remains a Stage 8 deliverable. | Pending |
