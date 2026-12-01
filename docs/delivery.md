# Submission archive and audit

The complete Stage 1–7 snapshot is commit `c81b422bbec81b2b576f7849b14edf8942dab11e`, pinned by `archive/pre-submission`. The repository originally tracked 335 files. The delivery archives 51 paths and adds four files, leaving 288 tracked paths. The 51 archived paths account for 29,602,265 bytes of file content. Git retains their historical objects.

| Area | Paths archived | Retained in the delivery |
|---|---:|---|
| EDA, splitting, model evaluation | 13 | Quality reports, statistics, predictions, model search and model selection |
| Early Mock Agent | 7 | The complete real Stage 4 run, including its trace |
| Knowledge comparison | 12 | Comparison data, recommendations, real traces and the failed attempt trace, GraphML, graph statistics and graph example figure |
| Formal evolution | 0 | All Stage 6 files, including locked protocol, lists, measurements, feedback, model states and receipts |
| Stage 7 analysis | 19 | Original ranks for all 240 measurements, complete sequences, main statistics, case evidence, decision analysis and figures 2, 4 and 5 |

The [delivery manifest](../results/final_analysis/stage7-seed42/delivery_manifest.json) records every archived path, the original analysis manifest's hash and the hashes for the current Stage 7 bundle. Obtain the original manifest from the complete archive with this command.

```bash
git show c81b422bbec81b2b576f7849b14edf8942dab11e:results/final_analysis/stage7-seed42/analysis_manifest.json
```

## Path dependencies

- `src/analyze_results.py` continues to use the two Stage 2 input splits, the Stage 1 reference FASTA and metadata, and all three knowledge files.
- Its historical evidence still resolves to the real Stage 4 trace and both completed real Stage 5 traces at their original paths. The Stage 3 `evaluation_summary.json` stays at its original path.
- Stage 5 offline reconstruction also consumes large prediction and analysis tables. Use the archived checkout described in the [README](../README.md). A full Stage 5 offline reconstruction from that checkout passed during delivery verification.
- Stage 7 rebuilds its original complete bundle in a separate directory. The submission keeps the compact publication view. The original Stage 7 manifest and all its associated files remain available together at the archive commit.
- The demo, local Stage 7 rebuilds, credentials, caches and temporary test fixtures are ignored by Git. Inspect the formal data and histories through the pinned archive or the saved study directories.

## Verification results

- The suite passed 70 automated tests.
- Both Mock demos completed three rounds at five selections per method and round. Each spent a budget of 60 small-fixture observations with zero real API calls. The synthetic fixture used 48 historical and 127 eligible variants. The disclosed GFP subset used 72 and 72. Both produced locked lists, receipts, feedback, a summary and an optimization curve.
- The cleaned tree regenerated the full 56-file Stage 7 output in an isolated directory from 240 observations and 198 distinct IDs. The 141 files present in the local formal run, including two local lock placeholders, matched their pre-cleanup SHA-256 hashes.
- README relative paths were checked against the delivery tree. Python commands were checked against their actual CLI entry points. Demo and Stage 7 commands were executed. Historical model fitting and the formal API experiment were outside this verification.

The [original Stage 1–7 snapshot](https://github.com/gesong474-cloud/AI4S_protein/tree/c81b422bbec81b2b576f7849b14edf8942dab11e) and the [Stage 8 submission repository](https://github.com/gesong474-cloud/AI4S_protein) are available on GitHub.
