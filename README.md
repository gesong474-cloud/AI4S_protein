# GFP Virtual Directed Evolution

## Project overview

This project evaluates whether an LLM can use previous fluorescence measurements to guide candidate search before a fitness model ranks variants. The benchmark uses *Aequorea victoria* GFP from ProteinGym. Four independently updated methods start with the same 3,000 observed variants and a pool of 42,714 unlabeled candidates.

| Method | Selection |
|---|---|
| Random | Uniform sampling without replacement |
| Model-only | Rank the remaining pool with one-hot Ridge |
| Standard LLM | Propose bounded searches from observed evidence, then rank their matches with Ridge |
| Knowledge-enhanced LLM | Add physicochemical rules and graph evidence before the same search and ranking pipeline |

The formal run used seed 42, three rounds of 20 measurements per method, and DeepSeek Flash for the two LLM arms. Candidates are locked before Oracle queries. Each guided arm retrains its own Ridge model after measurement.

## Repository structure

| Path | Contents |
|---|---|
| [src/](src/) | Data processing, training, prediction, Agent, search, Oracle, evaluation and demo code |
| [tests/](tests/) | Unit tests and synthetic integration tests |
| [data/](data/) and [models/](models/) | Raw and processed inputs, splits, reference and model artifacts |
| [prompts/](prompts/) and [knowledge/](knowledge/) | Agent instructions, residue properties, mutation rules and sources |
| [Formal experiment](results/evolution/stage6-deepseek-seed42/) | Locked protocol, recommendations, receipts, observations and decisions |
| [Offline analysis](results/final_analysis/stage7-seed42/) | Tables, representative GFP sequences, case studies and three key figures |
| [Delivery audit](docs/delivery.md) | Archive, cleanup scope and review checks |

## Data and environment

ProteinGym v1.3 supplies the `GFP_AEQVI_Sarkisyan_2016` fluorescence DMS assay and its 238-residue reference sequence. The benchmark uses original assay fitness scores. Its 2.5 threshold is the ProteinGym high-fitness cutoff. The archive has no measured reference-sequence fitness. [ProteinGym downloads](https://proteingym.org/download) · [Sarkisyan et al. 2016](https://pubmed.ncbi.nlm.nih.gov/27193686/)

Use Python 3.12, the verified environment. The archived experiment and final verification used Python 3.12.7. Install the pinned dependencies once.

```bash
python -m pip install -r requirements.txt
```

## Quick start

Run the API-free demo from the repository root. Both options use the deterministic `MockClient`. Default budget is five selections per method and round, for 60 simulated measurements. The synthetic mode creates 48 labeled and 127 unlabeled variants. The optional GFP mode draws 72 historical training variants and 72 candidates from measurements already disclosed in Stage 6. The GFP subset inherits the selection bias of that archive.

```bash
python src/run_demo.py
python src/run_demo.py --dataset gfp --output results/demo/gfp-example
python -m unittest discover -s tests -v
```

The demo creates a fresh ignored directory under `results/demo/`. Its `demo_manifest.json` identifies the source and score type. The `experiment/` subfolder holds the protocol, locked recommendations, feedback, `round_metrics.csv`, `evolution_summary.json` and `figure_1_cumulative_best.png`. A fixed output path must be new. The demo results are separate from the formal DeepSeek benchmark.

### Offline analysis of the formal run

```bash
python src/analyze_results.py --input results/evolution/stage6-deepseek-seed42 --output results/final_analysis/local-rebuild
```

This regenerates all Stage 7 artifacts and checks the saved Stage 6 receipts and locked rankings. The `local-*` output path is ignored by Git. No credentials, new measurements or retraining are required.

### Rebuild the pipeline in a separate checkout

The archive commit preserves the full Stage 1–7 tree. Run the development commands below in a separate checkout so generated artifacts remain isolated from the submission.

```bash
git worktree add --detach ../gfp-stage-rebuild c81b422bbec81b2b576f7849b14edf8942dab11e
cd ../gfp-stage-rebuild
python src/data_processing.py
python src/eda.py
python src/data_split.py --seed 42
python src/train_fitness.py
python src/evaluate_fitness.py
python src/run_agent.py --mode mock --k 20
```

For real API execution, copy [`.env.example`](.env.example) to `.env` in the checkout. Set `LLM_API_KEY` locally, `LLM_BASE_URL=https://api.deepseek.com` and `LLM_MODEL=deepseek-flash`. Git ignores the local `.env`. Use a clean checkout with the locked inputs for a new formal run. Those commands create new selections and incur provider usage.

```bash
python src/run_agent.py --mode llm --k 20
python src/run_agent.py --mode llm --knowledge --k 20
python src/run_evolution.py --output results/evolution/new-deepseek-run
```

To rebuild the **archived** Stage 5 comparison from saved predictions without API calls, use the complete checkout above.

```bash
python src/compare_knowledge.py --mode llm --resume-analysis results/knowledge_comparison/stage5-deepseek-pair
```

## Main results

The 240 formal measurements comprise 60 new observations per method. Elite means fitness at or above **3.7646905000624997**, the initial-history 95th percentile. Initial best was **4.0308440072400025** at `T62A:K131E:N170D`.

| Method | New mean | New maximum | High fitness | Elite | Above initial |
|---|---:|---:|---:|---:|---:|
| Random | 2.4970 | 3.8730 | 31/60 | 6/60 | 0 |
| Model-only | 3.7411 | 4.1079 | 60/60 | 27/60 | 1 |
| Standard LLM | 3.7818 | 4.1079 | 60/60 | 36/60 | 1 |
| Knowledge-enhanced LLM | 3.7138 | 4.0968 | 59/60 | 27/60 | 2 |

Standard LLM had the highest observed mean and elite count in this run. It shared the best variant `V163A:S175R` with Model-only. Knowledge selected more double mutants and found two different variants above the initial best. It also selected `Q184P`, which scored 1.3011 experimentally versus 3.6250 predicted. The LLM set search conditions before Ridge ranking. These are descriptive findings from a single seed and a fixed library.

- [Full Top-20 by method and round](results/final_analysis/stage7-seed42/tables/top20_recommendations_all_methods.csv), [formal protocol](results/evolution/stage6-deepseek-seed42/experiment_protocol.json) and [all measurements](results/evolution/stage6-deepseek-seed42/all_experimental_results.csv)
- [Optimization curves](results/final_analysis/stage7-seed42/figures/figure_2_optimization_performance.png), [site frequency and enrichment](results/final_analysis/stage7-seed42/figures/figure_4_mutation_positions_enrichment.png) and [mutation complexity](results/final_analysis/stage7-seed42/figures/figure_5_mutation_complexity.png)
- [Case studies](results/final_analysis/stage7-seed42/case_studies/case_studies.md), [decision analysis](results/final_analysis/stage7-seed42/agent_decisions/scientific_decision_analysis.md) and [delivery manifest](results/final_analysis/stage7-seed42/delivery_manifest.json)

## References and disclosure

- [ProteinGym](https://proteingym.org/download) and [the original GFP DMS experiment](https://pubmed.ncbi.nlm.nih.gov/27193686/) supplied data and metadata.
- scikit-learn implemented [Ridge](https://scikit-learn.org/1.5/modules/generated/sklearn.linear_model.Ridge.html) and the [Random Forest comparator](https://scikit-learn.org/1.5/modules/generated/sklearn.ensemble.RandomForestRegressor.html). [DeepSeek JSON output](https://api-docs.deepseek.com/guides/json_mode/) supported the formal hypotheses and critiques.
- [Kyte–Doolittle](https://web.expasy.org/protscale/pscale/Hydropath.Doolittle.html), [Grantham](https://doi.org/10.1126/science.185.4154.862) and [BLOSUM62](https://pmc.ncbi.nlm.nih.gov/articles/PMC50453/) supplied annotation scales. [requirements.txt](requirements.txt) pins the Python packages. Codex assisted with implementation, tests, graphics and drafting. [Full sources and AI disclosure](results/final_analysis/stage7-seed42/reference_sources.md)
- [GitHub repository](https://github.com/gesong474-cloud/AI4S_protein)
