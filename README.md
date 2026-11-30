# GFP fluorescence fitness

Stage 1 describes the measured GFP substitution landscape and prepares reproducible tables for subsequent experiments. It covers quality control and exploratory data analysis of the complete assay.

## Data

- [ProteinGym v1.3 downloads](https://proteingym.org/download). The DMS Substitutions archive supplies `data/raw/GFP_AEQVI_Sarkisyan_2016.csv`. The DMS reference table supplies the matching GFP row in `data/raw/DMS_substitutions.csv`. The download release is v1.3 and the version field on that reference row is 0.1.
- Sarkisyan et al. (2016), *Local fitness landscape of the green fluorescent protein*, [Nature, doi:10.1038/nature17995](https://doi.org/10.1038/nature17995). ProteinGym records a FACS fluorescence assay of *Aequorea victoria* GFP, with phenotype `mean_medianBrightness_per_aaseq` and directionality +1.

## Reproduce

The commands run from the repository root. The verified environment uses Python 3.12.7. Python 3.11 and 3.12 are compatible with the pinned dependencies.

```sh
python -m venv ../gfp-stage1-env
```

Activate the environment in PowerShell with `..\gfp-stage1-env\Scripts\Activate.ps1` or in bash with `source ../gfp-stage1-env/bin/activate`. Then run:

```sh
python -m pip install -r requirements.txt
python src/data_processing.py
python src/eda.py
```

Both scripts accept an optional `--root PATH` for a directory with the same layout. They read the raw inputs in place and regenerate the processed tables and EDA outputs.

## Methods

- Each variant ID is assigned in source row order. The quality report maps flagged IDs to source CSV line numbers and gives the reason and observed values. A failed quality check stops processing after the report is written. All passing records are retained in source order.
- Substitution positions are 1-based. The pipeline validates each substitution against the 238-residue reference and rebuilds each sequence for comparison. The processed CSV keeps each input DMS score verbatim. In the variant table, semicolon-separated positions and residue columns follow the order in `mutant`.
- A binary label of 1 uses `DMS_score >= 2.5`, the ProteinGym cutoff for this assay. The source CSV has no measured wild-type row. The FASTA records the reference sequence, and the quality report records the absence of a measured wild-type fitness.
- The long table stores one substitution occurrence per row and links it to the variant ID. Fitness stays at the variant level. Position mutation frequency is the fraction of all variants that carry a substitution at that position.
- The heatmap uses only records with one substitution. It retains `NA` for missing cells, including reference amino acid identities. Descriptive statistics use sample standard deviation and linear quantiles. The row-order analysis uses Pearson correlation, tie-aware Spearman correlation, and contiguous quartile blocks.

## Main results

The 51,714 variants yield 200,547 substitution occurrences. There are 1,084 independently measured single substitutions, 1,810 distinct substitutions across all variants, and 233 of 238 positions covered. Variants have 1 through 15 substitutions, with 35,584 having 1 through 4. The median DMS score is 3.2873. A total of 30,086 variants (58.18%) meet the cutoff. The original rows have an upward fitness trend (Spearman rho = 0.290), and their scores are nonmonotonic.

## Outputs

| File | Contents |
|---|---|
| `data/processed/gfp_wildtype.fasta` | Reference GFP sequence |
| `data/processed/gfp_metadata.json` | Assay metadata, literature, input versions and hashes |
| `data/processed/gfp_processed.csv` | Standardized, lossless variant table |
| `data/processed/gfp_mutations_long.csv` | Individual substitution occurrences, linked by variant ID |
| `results/eda/data_quality_report.json` | Row-level checks, assay counts, and wild-type measurement status |
| `results/eda/eda_summary.json` | Fitness and label statistics, candidate counts, coverage, single-substitution statistics, and source row-order assessment |
| `results/eda/fitness_by_mutation_count.csv` | Variant counts, proportions, fitness summaries, and threshold rates by mutation count |
| `results/eda/position_mutation_frequency.csv` | Mutation frequencies and substitution counts at every reference position |
| `results/eda/single_substitution_heatmap.csv` | Measured single-substitution fitness matrix |
| `results/eda/figure_1_dms_score_distribution.png` | Equal-width fitness histogram |
| `results/eda/figure_2_mutation_count_distribution.png` | Mutation count histogram |
| `results/eda/figure_3_fitness_by_mutation_count.png` | Fitness boxplots grouped by mutation count |
| `results/eda/figure_4_fitness_threshold_by_mutation_count.png` | Fraction at or above the ProteinGym cutoff by mutation count |
| `results/eda/figure_5_position_mutation_frequency.png` | Frequency of mutation at each reference position |
| `results/eda/figure_6_single_substitution_heatmap.png` | Measured single-substitution fitness with unmeasured cells in gray |

All six figures are PNGs at 300 DPI.

## Stage 2 — dataset splits

Stage 2 uses the full, quality-checked set of 51,714 variants. The four splits support distinct experiment roles:

| Split file | Variants | Role |
|---|---:|---|
| `train_initial.csv` | 3,000 | Shared initial experimental observations |
| `validation.csv` | 1,000 | Model selection and hyperparameter tuning |
| `test.csv` | 5,000 | Independent evaluation of predictor generalization within this assay |
| `candidate_pool.csv` | 42,714 | Unlabeled sequence proposals for virtual experiments |

Scikit-learn draws the initial training set, validation set and independent test set in that order from the remaining variants. The remainder forms the candidate pool. Each draw uses only mutation-count group (1, 2, 3, 4, 5, 6–7, 8–15). This preserves the representation of mutation loads while withholding fitness and binary labels from the partitioning decision. Seed 42 was specified in advance. Independent random streams shuffle the rows of each split after assignment.

### Identifiers and access

- The experiment ID is the hexadecimal SHA-256 hash of the complete ASCII sequence. Assignment begins in lexicographic hash order and is independent of the input row order. Use the ID for joins only. Keep it out of model features.
- The candidate table uses an explicit allowlist of sequence and mutation fields, along with the experiment ID. `data/splits/oracle_labels.csv` holds candidate fitness scores and has an independently randomized row order. Join only by experiment ID inside the future Virtual Experiment / Oracle module.
- `data/splits/split_manifest.csv` records the original-to-experiment ID mapping and split membership for reproducibility. Keep it out of model and Agent inputs. Keep the raw and processed source data, all EDA and split audits, Oracle labels, validation, and test data outside the Agent's accessible workspace. The repository organizes files by role. The future runner must enforce access through controlled Python functions and provide only permitted observations and experiment feedback.
- The independent test set is for final model evaluation. Keep its sequences and labels out of training, candidate scoring, virtual experiments and Agent decisions. This in-assay random split permits related mutational backgrounds across splits.

### Reproduce Stage 2

Use the Python environment described above. From the repository root:

```sh
python -m pip install -r requirements.txt
python src/data_split.py --seed 42 --train-size 3000 --validation-size 1000 --test-size 5000 --candidate-size 42714
python -m unittest discover -s tests -v
```

The four sizes must sum to 51,714. Omit `--candidate-size` to use the remaining count. Custom draw sizes must satisfy scikit-learn's per-group stratification constraints. The script checks the Stage 1 quality report and validates staged CSVs before publishing them. It verifies exact counts, disjointness, preservation of source values, candidate-to-Oracle correspondence, and reproducibility.

SHA-256 records the exact bytes read and written by a run. Checkout line-ending conversions can change input hashes, and rendering environments can change figure hashes.

### Stage 2 results

| Split | Samples | Mean fitness | Median fitness | Sample SD | Fitness ≥ 2.5 |
|---|---:|---:|---:|---:|---:|
| Initial training | 3,000 | 2.6516 | 3.3019 | 1.0635 | 57.77% |
| Validation | 1,000 | 2.6251 | 3.2371 | 1.0565 | 56.80% |
| Independent test | 5,000 | 2.6573 | 3.2783 | 1.0507 | 58.10% |
| Candidate pool | 42,714 | 2.6592 | 3.2900 | 1.0592 | 58.25% |

All four subsets contain all seven stratification groups. The largest difference in group share versus the full assay is 0.052 percentage points. Validation has the largest observed shift in threshold rate, 1.38 points below the full assay. All five 14-substitution records and both 15-substitution records are retained. The rare exact mutation counts need not occur in every split.

`results/splits/split_summary.json` contains the full offline audit, including fitness quantiles, integrity checks, random states, and SHA-256 hashes. `split_distribution.csv` contains exact counts and group proportions. The same directory holds two 300 DPI figures for the normalized mutation-count and fitness distributions. Keep these audits, including the candidate-pool fitness summaries, outside the Agent's inputs.

### Parameters reserved for virtual evolution

The future experiment starts with 3,000 measured samples, uses 3 evolution rounds of 20 experiments each (60 additional experiments total), and uses primary seed 42. The Oracle returns experimentally measured DMS scores. Random Mutation, Model-only, LLM Agent, and Knowledge-enhanced LLM Agent share the same initial, validation, test and candidate splits and budget. Each method maintains its own experiment history.

## Stage 3 — fitness predictor

Stage 3 fits Count-only, Ridge and Random Forest regressors to the 3,000 initial measurements. The training script evaluates alternatives on the 1,000 validation samples and persists the chosen family, hyperparameters and artifact hashes before the test script opens the 5,000 independent test labels. There is no refit on validation data. The optional candidate smoke test predicts all 42,714 unlabeled sequences in batches of 1,024.

Run from the repository root with Python 3.12 and the pinned dependencies:

```sh
python -m pip install -r requirements.txt
python src/train_fitness.py
python src/evaluate_fitness.py --candidate-smoke
python -m unittest discover -s tests -v
```

The sparse CSR features use float32, with 20 amino acids in the fixed order `ACDEFGHIKLMNPQRSTVWY` at each of 238 positions. Ridge uses the 4,760 position-major values. Random Forest appends the Hamming distance to the reference as feature 4,761. The baseline uses that distance alone and estimates means from the training labels by exact count, then group, then overall. The model receives sequence-derived features only. The training process reads the reference, metadata, initial training and validation files. The evaluation process opens the test file after it verifies the model-selection lock and artifact hashes. Oracle labels and full-dataset EDA are outside both pipelines.

Validation Spearman sets a 0.01 eligibility window relative to the best defined score. Inside the window, higher high-fitness validation Spearman wins, followed by a prespecified preference for simpler models. Apply the rule first within each family and again across the three representatives. The high-fitness threshold is the assay metadata cutoff of 2.5. Top-k score ties are ordered using a seed-42 hash of the experiment ID, independent of labels. IDs are used for joins and evaluation tie ordering.

The four joblib artifacts are generated under `models/` by the training command. The compact Count-only, Ridge and selected models are tracked. The 14 MB forest file and locally refitted artifacts are Git-ignored. Regenerate all four artifacts before running the three-model evaluation from a fresh clone. Load trusted artifacts from the `src` Python import path:

```python
from fitness_model import FitnessPredictor

model = FitnessPredictor.load("models/fitness_predictor.joblib")
single_score = model.predict(sequence)
batch_scores = model.predict(sequences, batch_size=1024)
model.fit([{"sequence": measured_sequence, "fitness": measured_fitness}])
model.save("models/refitted.joblib")
```

Pass the complete set of permitted labeled observations for a fixed-hyperparameter refit. Save each run in its own directory to retain prior artifacts.

| Result under `results/fitness_model/` | Contents |
|---|---|
| `hyperparameter_search.csv` and `model_selection.json` | Every trial, validation metrics, timing, fixed selection and input/model hashes |
| `training_summary.json` and `evaluation_summary.json` | Feature memory, software versions, reload check, test metrics, fallback and candidate smoke checks |
| `model_metrics.csv`, `model_metrics_by_mutation_count.csv`, `top_k_performance.csv` | Overall, high-fitness, per-group and Top-k results |
| `validation_predictions.csv` and `test_predictions.csv` | Variant-level predictions and signed residuals for each best family configuration |
| `prediction_error_analysis.csv` | Observed best, overestimated and underestimated cases for the selected model |
| `figure_*.png` | Five independent-test figures at 300 DPI |

Independent test results and the failure-case audit are offline evaluation artifacts.

The seed-42 run locked Ridge with `alpha=10` and the sparse-compatible `lsqr` solver. Spearman was 0.8131 on validation, 0.8082 on the independent test set and 0.5140 on its high-fitness subset. Ridge's test Top-20 hit rate was 0%, and its predictions ranged from −1.3898 to 4.1742. The forest achieved a 5% test Top-20 hit rate. These test observations are recorded for offline interpretation of the validation-locked models.

## Stage 4 — single-round scientific agent

The workflow analyzes current observations, obtains structured hypotheses, searches the unlabeled pool, scores exact matches with the locked Stage 3 Ridge predictor, and reviews the ranked recommendations. Each run writes to a new directory under `results/agent/`.

| Component | Role |
|---|---|
| `data_analyst.py` | Summarize the current history, distinguish independently measured single substitutions, calculate matched count associations, and report supported observed pair presence |
| `llm_client.py` and `hypothesis_generator.py` | Obtain up to three JSON hypotheses, validate strategies and evidence, and reject malformed responses |
| `mutation_designer.py` | Find exact substitution combinations, true sequence Hamming neighborhoods, or changes at targeted reference positions |
| `agent.py` | Deduplicate and score the matched set, apply the Stage 3 seed-42 ranking rule and record provenance |
| `scientific_critic.py` and `run_agent.py` | Verify recommendation membership, sequence and evidence references, request structured review, and save the run |

### Run modes

Install the pinned dependencies in the existing Python 3.12 environment and run from the repository root.

```sh
python -m pip install -r requirements.txt
python src/run_agent.py --mode mock --k 20
python -m unittest discover -s tests -v
```

For a real run, copy `.env.example` to `.env` or set the three variables in the environment. Supply `LLM_API_KEY`, `LLM_BASE_URL` (for example, the provider's HTTPS URL ending in `/v1`), and `LLM_MODEL`. The endpoint must support OpenAI-compatible chat completions with JSON object output. Environment variables take precedence over the local `.env`.

```sh
python src/run_agent.py --mode llm --k 20
```

The real client sends JSON schema instructions and validates responses before using them. For the official DeepSeek endpoint (`https://api.deepseek.com` with an optional `/v1`), it explicitly disables thinking mode when requesting a JSON object. It uses a 90-second per-attempt timeout and up to three attempts per structured call. The historical Stage 4 run used a 24,000-byte input limit and output caps of 2,300 and 6,400 tokens. The shared settings below apply to new runs. Prompts exclude full candidate sequence arrays. Each recommendation review receives only applicable historical evidence references. Missing configuration or failed real calls are reported with the execution mode. The preserved Mock run uses the deterministic `gfp-mock-v1` fixture and zero external API calls. [DeepSeek JSON output documentation](https://api-docs.deepseek.com/guides/json_mode/)

### Search, evidence and access

The evidence support threshold defaults to five and can be set with `--min-support`. Each matched substitution comparison holds the **exact** mutation count fixed, reports both sample counts, and flags comparisons below the support threshold. Pair-presence data can include other substitutions. Evidence IDs reference observations or statistical summaries, and proposed combinations remain hypotheses. The assay threshold is 2.5 and a measured wild-type score is unavailable.

Validated strategy parameters determine what gets scored. The combination rule requires at least the requested number of preferred substitutions. Parent search uses sequence-to-parent Hamming distance. Site-focused search uses the required number of distinct target positions and, if supplied, at least one preferred substitution at those positions. The agent verifies reference residues, excludes previously measured variants and carries every matching hypothesis ID through scoring. If the exact set is smaller than k, the agent sends actual match counts and requests up to two revisions. A separate, labeled model-only fallback can fill remaining slots from the remaining pool. The critic leaves the ranking and membership fixed.

The only data and model inputs are the initial training CSV, the unlabeled candidate CSV, the reference FASTA and metadata, and the saved Ridge model. The loader validates the exact candidate column allowlist, the model configuration and the sequence identifiers. The LLM receives structured data through two fixed prompts with no tools. Validation, test, Oracle, raw data and whole-dataset reports are outside the Agent's input interface. The tests check the loader and show that different valid Mock decisions send different candidates to the predictor.

The saved run contains `data_analysis.json`, `hypotheses.json`, `candidate_search_summary.json`, `candidate_predictions.csv`, `scientific_review.json`, `recommendations.csv` and `agent_trace.json`. The trace includes input hashes, decisions, candidate set fingerprints, match counts, retries, elapsed time and available API token usage. The recommendation and scored-candidate CSVs mark the execution mode. Predictions are unclipped Ridge estimates with unknown experimental candidate fitness.

The study covers one recommendation round. Observational associations and model rankings can be sensitive to substitutions in the same background. Evidence-ID validation verifies attribution and applicability. The critic can cite same-site evidence, while a deterministic check rejects mutation names absent from a candidate in its prose. Free-text review still requires scientific judgment.

### Verified DeepSeek run

The [real run](results/agent/20261129T152050Z-llm-866ef86e) used the official DeepSeek endpoint and returned `deepseek-flash` for the hypothesis and critic requests. It completed in 31.04 seconds and used 21,852 tokens across three calls, including one rejected critic response. The three rules matched 74, 4 and 73 candidates. Ridge scored 135 distinct candidates, and a corrected critique reviewed all 20 nominations. The run used no search revisions or model-only fallback.

The [previous Mock run](results/agent/20261129T144309Z-mock-96dee696) remains separate. It scored 3,119 candidates, of which 10 also matched the real DeepSeek plan. Both runs used the same locked Ridge predictor and candidate pool. The scored-set comparison shows the effect of the search decisions, with experimental candidate scores outside the scope of both runs.

## Stage 5 — knowledge-enabled paired comparison

The new pair uses the Stage 4 workflow in two modes. Both arms share the measured-history summary, candidate pool, locked Ridge model, hard checks, three search strategies, selection and tie-breaking. The knowledge arm adds a bounded, attributable packet to hypothesis generation and adds candidate-specific chemistry to scientific review. Review runs after the ranking has been fixed. Offline physicochemical annotation uses the same Python function in both arms after recommendations are saved.

### Static and dynamic knowledge

- `knowledge/amino_acid_properties.json` stores the 20 standard amino acids. The Kyte–Doolittle index, Grantham polarity `p`, and Grantham side-chain volume `v` preserve the values from their respective sources. Qualitative charge and polarity describe the side chain near neutral pH with environment qualifications for His, Cys and Tyr. `knowledge/sources.json` records each source, scale and unit convention. [ExPASy hydropathy](https://web.expasy.org/protscale/pscale/Hydropath.Doolittle.html) · [Grantham Table 1 data](https://maialab.org/grantham/reference/amino_acids_properties.html)
- `src/mutation_annotation.py` loads BLOSUM62 from Biopython and calculates mutant-minus-reference deltas, sign categories, charge reversals, polarity and aromaticity changes, and Gly/Pro/Cys flags. BLOSUM62 is a substitution log-odds scale. [Henikoff and Henikoff (1992)](https://doi.org/10.1073/pnas.89.22.10915)
- `knowledge/mutation_rules.json` defines four shared hard constraints. K01 and K02 prioritize direct single measurements and adequately supported matched associations. K03, K04 and K07 cover chemistry and context flags. K05 and K06 cover mutation load and parent neighborhoods. K08 cautions on combinations. K09 allows strong history to outweigh generic flags. K10 maintains the classification and measurement boundaries. Both arms can explicitly choose a cap of 1–15 with a rationale. No cap is implicit.
- `src/knowledge_graph.py` builds a NetworkX graph with typed relations and history-only measured nodes. `query` can retrieve a local neighborhood by substitution, position or measured variant ID. Association and co-occurrence edges record observational evidence.
- `src/knowledge_retriever.py` selects local residue and mutation records for the compact common summary. It also supplies bounded graph relations, rules and evidence references. Hypothesis citations must be in scope and review citations must apply to the particular candidate. The common summary includes up to four supported negative associations as well as the existing measured records.

### Run the comparison

Use the pinned Python 3.12 dependencies. The same fixed live protocol is written to disk before requests. The standard arm runs first and the knowledge arm second. Both use `deepseek-flash`, temperature 0, 90-second timeout, a 48,000 UTF-8 byte input limit, output caps of 3,200 and 8,500 tokens for the two phases, and three attempts per structured call. Seed 42 governs the shared ranking tie-break. The trace records actual input sizes and the knowledge payloads.

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python src/compare_knowledge.py --mode mock
python src/compare_knowledge.py --mode llm
```

Live mode reads the local ignored `.env` through the existing API loader. Each invocation creates a new pair directory under `results/knowledge_comparison/`. Optional `--output` takes a new directory. `--resume-analysis PATH` rebuilds offline reports from a completed pair without making API calls. If the knowledge critic exhausts its attempts after a validated search, `--resume-critic PATH` restores the frozen candidate set and ranking and reviews only those candidates in two batches of ten. The original trace stays in the pair and the comparison counts its calls and failures. Prior Stage 4 runs remain available under `results/agent/`.

The pair includes both arm directories, a protocol, comparison summary, hypotheses and nominations tables, substitution-event and per-variant property tables, position counts, a knowledge-utilization audit, node and edge CSV exports, GraphML, and seven 300 DPI figures. Reports distinguish equal weight per variant from equal weight per substitution event. Mean pairwise Hamming distance uses all 190 pairs of the Top-20 full sequences.

One pair can show which rules were used and how searches and recommendations differed. It cannot distinguish all run-to-run LLM variability from the effect of knowledge input. Properties and Ridge estimates support prioritization for future measurement. Pretraining exposure to public GFP information remains possible.

### Recorded real DeepSeek pair

The [Stage 5 pair](results/knowledge_comparison/stage5-deepseek-pair) shared the same measured-history summary and Ridge artifact. The standard arm matched and scored 106 candidates. The knowledge arm matched 13 with its validated rules. A search revision failed validation, after which the shared fallback scored the remaining eligible candidates and filled seven slots. The knowledge critic initially failed its structured review checks. Its review-only recovery verified the original candidate-set fingerprint and reused the ranking without resampling hypotheses. Both the failed trace and completed result are stored.

| Metric | Standard | Knowledge |
|---|---:|---:|
| Hypothesis coverage of pool | 0.2482% | 0.0304% |
| Candidates scored | 106 | 42,714 |
| Model-only fallback nominations | 0 | 7 |
| Mean predicted fitness in Top-20 | 3.8590 | 3.6649 |
| Maximum predicted fitness in Top-20 | 4.0604 | 4.1530 |
| Mean pairwise Hamming distance | 5.295 | 5.500 |
| Equal-variant mean BLOSUM62 | 0.640 | 0.403 |
| Charge reversal per substitution event | 10.45% | 7.81% |
| Polarity change per substitution event | 17.91% | 34.38% |
| Real API calls including failed replies | 4 | 11 |

## Stage 6 · Virtual directed evolution

The formal benchmark starts from the 3,000 initial observations and the 42,714 unlabeled candidates. Each method runs three rounds with a budget of 20 variants per round. The fixed method order is Random, Model-only, Standard LLM and Knowledge-enhanced LLM. Random samples existing candidates uniformly without replacement using seed 42. Model-only ranks every remaining candidate using Ridge and the Stage 3 tie rule. Both Agents use the same candidate tools, labeled-history summary, previous-round feedback format, ranking, retries, and model-only fallback. The knowledge arm also receives deterministic chemistry, rules and graph retrieval. Site-focused searches require the declared number of mutated target positions and at least one exact preferred substitution when that list is present. Combination searches can require multiple exact substitutions.

Each method has separate history, remaining candidate IDs and checkpoints. The three guided arms start from the same locked Stage 3 predictor. Each then fits its own one-hot Ridge model after a round with `alpha=10`, `solver=lsqr`, `tol=1e-7` and `max_iter=3000`. From round two, an Agent can cite the previous batch's actual outcomes and retain, revise or deprioritize a round-scoped hypothesis, or propose a new one. Only the knowledge arm rebuilds a graph from its current measurements. K01 requires a cited high-fitness independently measured single substitution. All thresholds use initial measured data. The high-fitness threshold is 2.5 and the elite threshold is the linear 95th percentile of the initial fitness distribution. Fitness equal to a threshold counts as a hit. Improvements must strictly exceed the full-precision initial best.

`src/evolution.py` locks and hashes proposals for all four arms before calling `src/oracle.py` as a child process. Only the Oracle process opens the protected label file. Its atomic method-round receipt contains only selected labels and serves as the budget ledger. Replaying a completed or interrupted run reuses existing recommendations and receipts. Candidate membership and within-method duplication are checked before measurement. The Python process and file interfaces separate experiment access. They run under the same operator account. Agent payloads contain only scoped experiment data and the API exposes no tools. Oracle children receive no `LLM_*` environment variables.

Critic calls happen after a recommendation list is locked and review at most 10 variants per batch. Bounded failures preserve the deterministically validated recommendations and record unavailable reviews. An initial hypothesis failure triggers full model-only fallback. A shortfall after search revisions preserves valid guided slots and fills the remainder from the Ridge ranking. Fallback and guided measurements are counted independently in `fallback_performance.csv`. Hypothesis attributions can overlap. A hypothesis with no measured recommendations has unavailable experimental statistics. Error examples use residual `predicted - measured` and a minimum absolute residual of 0.5. Random has no predictive score or error.

Use Python 3.11 or newer. Run the synthetic three-round test suite before making any formal Oracle calls. The real command requires the local ignored `.env` configured for `deepseek-flash`. Commit the source and locked inputs first. A new formal command creates a new run, charges API usage and can yield different LLM decisions even with unchanged generation settings. Use `--resume` for an interrupted run in the original checkout with the exact locked source and input bytes. Use `--report-only` to regenerate figures and tables from the published receipts. Git preserves LF in the hashed Stage 6 CSV and JSON files when checking them out.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python src/run_evolution.py --output results/evolution/my-deepseek-seed42
python src/run_evolution.py --resume --output results/evolution/my-deepseek-seed42
python src/run_evolution.py --report-only results/evolution/my-deepseek-seed42
```

The run directory records the pre-Oracle protocol, input and model hashes, Oracle integrity seal, all 240 method-specific observations, cumulative and per-round metrics, prediction errors, hypothesis decisions, overlap and mutation counts, and seven 300 DPI figures. Each method folder holds its initial checkpoint and per-round lock, receipt, updated history, feedback and model where applicable. The Agent traces retain API attempts and evidence sent to the model. Only revealed observations appear in the report. The comparison covers one seed and a fixed pool of existing GFP substitutions. It estimates behavior on this benchmark library rather than performance across arbitrary sequences or in prospective laboratory experiments.

### Recorded formal run

The [Stage 6 run](results/evolution/stage6-deepseek-seed42) charged exactly 240 measurements for 198 distinct candidates. Each arm ended with 3,060 observations and 42,654 remaining candidates. The initial best was `T62A:K131E:N170D` at 4.0308440072400025, the initial mean was 2.6515651030772736, and the elite cutoff was 3.7646905000624997. The protocol records the local pre-experiment source commit. The [GitHub source commit](https://github.com/gesong474-cloud/code/commit/b1b33fb173b1ad6bc60f7243a2d6080e364bb506) has the exact same Git tree. [Locked protocol](results/evolution/stage6-deepseek-seed42/experiment_protocol.json) · [All 240 measurements](results/evolution/stage6-deepseek-seed42/all_experimental_results.csv)

| Method | Mean of 60 measurements | Best observed | Improvement | High | Elite | Above initial best |
|---|---:|---:|---:|---:|---:|---:|
| Random | 2.4970 | 4.0308 | 0.0000 | 31 | 6 | 0 |
| Model-only | 3.7411 | 4.1079 | 0.0770 | 60 | 27 | 1 |
| Standard LLM | 3.7818 | 4.1079 | 0.0770 | 60 | 36 | 1 |
| Knowledge-enhanced LLM | 3.7138 | 4.0968 | 0.0660 | 59 | 27 | 2 |

The Standard Agent retained its measured search on positions 146, 38 and 163 across both feedback rounds. The knowledge arm retained its local and site searches and introduced a combination query using its new Round 1 best `K156E:Q184L`. That new query yielded two measured nominations in Round 3, neither of which reached the elite cutoff. The Round 2 knowledge recommendation `Q184P` scored 1.3011 experimentally versus 3.6250 predicted. Round 3 retained the parent search despite this failure. Agent reviewers completed all six rounds after bounded retries. Neither Agent used fallback. The 31 real API calls used 245,988 reported tokens and included 13 invalid-output attempts. [Round metrics](results/evolution/stage6-deepseek-seed42/round_metrics.csv) · [Hypothesis evolution](results/evolution/stage6-deepseek-seed42/agent_strategy_evolution.json) · [Prediction errors](results/evolution/stage6-deepseek-seed42/prediction_error_metrics.csv)

Some accepted LLM prose overstated its own search conditions. For example, Knowledge Round 1 H3 described two exact preferred substitutions while its executable query required two target positions and any one preferred substitution. Knowledge Round 2 H3 described one additional supported substitution. Its query enforced the two named substitutions and a total mutation count of at most four. Excluding the measured parent meant unmeasured matches carried at least one additional change, with no evidence requirement for that change. The original prose, executable query and outcomes remain in the ledger. Interpret matches using the locked structured parameters. The run was not repeated to change these decisions. The synthetic and existing suites passed all 58 tests. A completed replay preserved all 12 recommendation locks, 12 Oracle receipts and the API logs without consuming new budget.

## Stage 7 · Offline results and visualization

The offline analysis reconciles every Stage 6 result with its pre-measurement recommendation and recorded receipt. It checks original order, the sequence and mutation fields, method-level independence, locked thresholds and source hashes. The analysis manifest includes every Stage 6 input file hash and every generated output hash. It uses the already disclosed outcomes, the labeled initial history and the unlabeled pool. The CLI requires no credentials, training, Oracle queries or API calls.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python src/analyze_results.py --input results/evolution/stage6-deepseek-seed42 --output results/final_analysis/stage7-seed42
```

The Standard LLM selected 36 elite variants and averaged 3.7818, with site 163 in 47 of 60 recommendations. Its 43.4× site 163 enrichment remained after exact mutation-count adjustment. The Knowledge LLM's local route emphasized positions 184 and 158. It selected 37 double mutants and two variants above the initial best, with 27 elite variants overall. Its severe Q184P overprediction remains included. The LLM chose search conditions before Ridge ranking. Observed feedback use included retaining productive branches and proposing a new branch, with limited adaptation to low fitness and unavailable combinations. The single repeated benchmark trajectory supports descriptive comparisons.

- [Stage 7 analysis](results/final_analysis/stage7-seed42/stage7_analysis.md) and [all 240 locked recommendations](results/final_analysis/stage7-seed42/tables/top20_recommendations_all_methods.csv)
- [Per-method and round Top-20 tables](results/final_analysis/stage7-seed42/tables/top20/round_recommendation_summary.md) and [representative GFP sequences](results/final_analysis/stage7-seed42/sequences/representative_sequences.fasta)
- [Site evidence](results/final_analysis/stage7-seed42/tables/prioritized_site_evidence.csv), [substitutions](results/final_analysis/stage7-seed42/tables/prioritized_substitution_evidence.csv), [mutation complexity](results/final_analysis/stage7-seed42/tables/mutation_complexity_summary.csv) and [physicochemical profiles](results/final_analysis/stage7-seed42/tables/method_property_comparison.csv)
- [Six cases](results/final_analysis/stage7-seed42/case_studies/case_studies.md), [scientific decision analysis](results/final_analysis/stage7-seed42/agent_decisions/scientific_decision_analysis.md) and [eight figure captions](results/final_analysis/stage7-seed42/figure_captions.md)
- [Assessment checklist](results/final_analysis/stage7-seed42/assessment_requirements_checklist.md), [external sources and AI disclosure](results/final_analysis/stage7-seed42/reference_sources.md) and [SHA-256 manifest](results/final_analysis/stage7-seed42/analysis_manifest.json)

The Top-20 sets overlap at three sequences (Jaccard 0.0811). The knowledge maximum was a model-only fallback, so it cannot be attributed to a knowledge-guided match. The observed-history graph contains 8,591 nodes and 19,360 edges. Full event- and variant-weighted statistics, assay evidence references and call records are in the comparison directory.

The example Mock run uses 3,000 measured variants and a pool of 42,714 unlabeled variants. Its three search rules match 14, 131 and 2,989 variants, with 3,119 distinct sequences scored and no fallback. Eighteen of the 20 recommendations contain a substitution at position 153. This concentration reflects the search and ranking used in this run. Real API evaluation requires the provider configuration described above.
