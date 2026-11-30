"""Audit and analyze the saved Stage 6 GFP experiment using only disclosed outcomes."""

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from textwrap import wrap

import numpy as np

from data_processing import file_sha256
from evolution_files import METHODS, RECEIPT_FIELDS, load_csv, load_json, load_locked, load_receipt, round_path, save_csv, save_json
from evolution_report import DISPLAY
from experiment_feedback import FEEDBACK_FIELDS, variant_feedback
from features import ID, check_disjoint, load_reference, load_split
from mutation_annotation import KNOWLEDGE_FILES, MutationAnnotator
from mutation_designer import validate_variant
from stage7_metrics import mutation_tokens, performance_tables, property_tables, site_tables, summarize
from stage7_presentation import build_cases, captions, documentation, figures, scientific_decisions

RUN_NAME = "stage6-deepseek-seed42"
OUTPUT_NAME = "stage7-seed42"
STAGE3_SUMMARY = "results/fitness_model/evaluation_summary.json"
BASE_INPUTS = ("data/splits/train_initial.csv", "data/splits/candidate_pool.csv",
               "data/processed/gfp_wildtype.fasta", "data/processed/gfp_metadata.json", *KNOWLEDGE_FILES)
HISTORICAL = {
    "Stage 4": {"llm_agent": "results/agent/20261129T152050Z-llm-866ef86e/agent_trace.json"},
    "Stage 5": {"llm_agent": "results/knowledge_comparison/stage5-deepseek-pair/standard/20261130T031354Z-llm-a534bd65/agent_trace.json",
                "knowledge_agent": "results/knowledge_comparison/stage5-deepseek-pair/knowledge/20261130T031959Z-llm-ce91cf14/agent_trace.json"},
}
CASES = ("V163A:S175R", "K156E:Q184L", "Y39N:K158R", "Q184P")


def snapshot(directory):
    files = sorted(path for path in directory.rglob("*") if path.is_file())
    if any(not path.resolve().is_relative_to(directory.resolve()) for path in files):
        raise ValueError("Input directory contains a file pointing outside its archive")
    return {path.relative_to(directory).as_posix(): file_sha256(path) for path in files}


def matches_lf_snapshot(path, expected):
    """Handle a Windows checkout of inputs originally locked with LF endings."""
    contents = path.read_bytes()
    return b"\r\n" in contents and hashlib.sha256(contents.replace(b"\r\n", b"\n")).hexdigest() == expected


def keyed(rows):
    output = {}
    for row in rows:
        key = row["method"], int(row["round"]), row[ID]
        if key in output:
            raise ValueError(f"Duplicate experiment row {key}")
        output[key] = row
    return output


def matches_serialized(expected, serialized):
    for key, value in expected.items():
        actual = serialized[key]
        if isinstance(value, list):
            actual = json.loads(actual)
        elif value is None:
            actual = None if not actual else actual
        elif isinstance(value, (int, float)):
            actual = float(actual) if actual else None
        if actual != value:
            return key
    return None


def verify_batch(method, number, locks, receipts, central, log, pool, reference, thresholds, reviews):
    selected = variant_feedback(locks, receipts, method, number, thresholds["high"])
    for row, receipt in zip(selected, receipts, strict=True):
        ident = method, number, row[ID]
        if ident not in central or ident not in log:
            raise ValueError(f"Missing aggregate result or query log for {ident}")
        error = matches_serialized(row, central.pop(ident))
        if error or log.pop(ident) != receipt:
            raise ValueError(f"Locked score, Oracle log or experiment record differs at {ident} field {error}")
        candidate = pool.get(row[ID])
        if candidate is None or any(str(row[key]) != candidate[key] for key in ("mutant", "sequence", "mutation_count")):
            raise ValueError(f"Saved nomination differs from the candidate sequence at {ident}")
        validate_variant(candidate, reference)
        score = row["experimental_fitness"]
        row.update(high_hit=score >= thresholds["high"], elite_hit=score >= thresholds["elite"],
                   exceeds_initial_best=score > thresholds["initial_best"],
                   scientific_rationale=reviews.get(row[ID], {}).get("scientific_rationale"))
    return selected


def verify_results(run, protocol, initial, pool, reference):
    if (tuple(protocol["method_order"]) != METHODS or protocol["rounds"] != 3 or protocol["budget_per_round"] != 20
            or protocol["seed"] != 42 or protocol["llm"]["mode"] != "llm"):
        raise ValueError("Expected the locked Stage 6 real benchmark of four methods, three rounds and budget 20")
    scores = [float(row["fitness"]) for row in initial]
    thresholds = protocol["thresholds"]
    best = thresholds["initial_best_variant"]
    if (thresholds["high"] != 2.5 or max(scores) != thresholds["initial_best"]
            or float(np.quantile(scores, .95, method="linear")) != thresholds["elite"]
            or float(np.mean(scores)) != thresholds["initial_mean"]
            or not any(row[ID] == best[ID] and row["mutant"] == best["mutant"]
                       and float(row["fitness"]) == best["fitness"] == max(scores) for row in initial)):
        raise ValueError("Initial thresholds or benchmark best disagree with the locked protocol")
    central_rows = load_csv(run / "all_experimental_results.csv", FEEDBACK_FIELDS)
    central, log = keyed(central_rows), keyed(load_csv(run / "oracle_query_log.csv", RECEIPT_FIELDS))
    records, traces, seen_scores = [], {}, {}
    for method in METHODS:
        seen = set()
        for number in range(1, 4):
            folder = round_path(run, method, number)
            locks, manifest = load_locked(run, method, number, protocol)
            verify_round_order = [row[ID] for row in central_rows if row["method"] == method and int(row["round"]) == number]
            if verify_round_order != manifest["variant_ids"]:
                raise ValueError(f"Aggregate rows were reordered relative to the lock for {method}/{number}")
            receipts = load_receipt(folder / "oracle_results.csv", method, number, manifest)
            advice = {}
            if method in METHODS[2:]:
                trace = load_json(folder / "agent_trace.json")
                selection = load_json(folder / "selection_trace.json")
                if trace["search_summary"] != selection["search_summary"]:
                    raise ValueError(f"Agent trace differs from locked search for {method}/{number}")
                advice = {row[ID]: row for row in trace["scientific_reviews"]}
                traces[method, number] = trace
            batch = verify_batch(method, number, locks, receipts, central, log, pool, reference, thresholds, advice)
            feedback = load_json(folder / "experimental_feedback.json")["observations"]
            subset = [dict((key, row[key]) for key in FEEDBACK_FIELDS) for row in batch]
            if feedback != subset:
                raise ValueError(f"Feedback does not match saved observations for {method}/{number}")
            for row in batch:
                key, score = row[ID], row["experimental_fitness"]
                if key in seen or seen_scores.get(key, score) != score:
                    raise ValueError(f"Inconsistent repeat across method ledger or scores for {method}/{key}")
                seen.add(key)
                seen_scores[key] = score
            records.extend(batch)
    aggregate = load_json(run / "evolution_summary.json")
    if (central or log or len(records) != 240 or aggregate["charged_experiments"] != 240
            or aggregate["unique_variant_ids_across_methods"] != len(seen_scores)):
        raise ValueError("Unexpected rows or missing experiments in the Stage 6 ledger")
    return records, traces


def compare_saved_metrics(run, performance):
    fields = {"n": "n", "mean": "mean", "median": "median", "min": "min", "max": "max",
              "sample_sd": "sample_sd", "high_count": "high_count", "elite_count": "elite_count",
              "high_rate": "high_fraction", "elite_rate": "elite_fraction", "mae": "mae", "rmse": "rmse",
              "best_observed": "best_observed", "exceeding_initial_best": "exceeding_initial_best"}
    for file, key, extra in (("round_metrics.csv", "round_performance_summary",
                              {"exceeding_previous_cumulative_best": "exceeding_previous_best"}),
                             ("cumulative_metrics.csv", "cumulative_performance_summary", {"improvement": "improvement"})):
        source = {(r["method"], int(r["round"])): r for r in load_csv(run / file)}
        expected = performance[key]
        if len(source) != len(expected):
            raise ValueError(f"Incorrect number of rows in {file}")
        for row in expected:
            saved = source[row["method"], row["round"]]
            for field, column in (fields | extra).items():
                value = row[field]
                valid = not saved[column] if value is None else bool(saved[column]) and math.isclose(
                    float(saved[column]), value, rel_tol=1e-13, abs_tol=1e-15)
                if not valid:
                    raise ValueError(f"Independent {field} differs from {file} for {row['method']}/{row['round']}")
    saved_overlap = {(r["method_a"], r["method_b"]): r for r in load_csv(run / "recommendation_overlap.csv") if r["round"] == "all"}
    for row in performance["pairwise_method_comparison"]:
        saved = saved_overlap[row["method_a"], row["method_b"]]
        if int(saved["overlap"]) != row["overlap"] or not math.isclose(float(saved["jaccard"]), row["jaccard"]):
            raise ValueError(f"Independent method overlap differs for {row['method_a']}/{row['method_b']}")
    prediction = {(r["method"], int(r["round"])): r for r in load_csv(run / "prediction_error_metrics.csv")}
    for row in performance["round_performance_summary"]:
        saved = prediction[row["method"], row["round"]]
        if int(saved["prediction_count"]) != row["prediction_n"] or any(
                (not saved[key] if row[key] is not None else bool(saved[key]))
                or (row[key] is not None and not math.isclose(row[key], float(saved[key]))) for key in ("mae", "rmse")):
            raise ValueError(f"Prediction errors differ for {row['method']}/{row['round']}")


def write_tables(directory, tables):
    for name, rows in tables.items():
        if not rows:
            raise ValueError(f"Required table {name} is empty")
        save_csv(directory / f"{name}.csv", list(rows[0]), rows)


def representative_sequences(records, initial, reference, thresholds, directory):
    show = {ID: None, "method": None, "round": None, "predicted_fitness": None, "experimental_fitness": None,
            "selection_source": None, "hypothesis_ids": []}
    best = next(row for row in initial if row[ID] == thresholds["initial_best_variant"][ID])
    validate_variant(best, reference)
    entries = [{"name": "Reference", "sequence": reference, "mutation_positions": [], "mutation_count": 0, **show},
               {"name": best["mutant"], "sequence": best["sequence"],
                "mutation_positions": list(mutation_tokens(best["mutant"], reference)[1]), "mutation_count": int(best["mutation_count"]),
                **(show | {ID: best[ID], "method": "initial_history", "round": 0,
                            "experimental_fitness": float(best["fitness"]), "selection_source": "historical_experiment"})}]
    for mutant in CASES:
        found = [row for row in records if row["mutant"] == mutant]
        if not found:
            raise ValueError(f"Requested representative variant is absent: {mutant}")
        entries.extend({"name": mutant, "sequence": row["sequence"],
                        "mutation_positions": list(mutation_tokens(mutant, reference)[1]), "mutation_count": row["mutation_count"],
                        **{field: row[field] for field in show}} for row in found)
    write_tables(directory, {"representative_variants": entries})
    unique = list({row["name"]: row for row in entries}.values())
    fasta = "\n".join(">" + row["name"] + "\n" + "\n".join(wrap(row["sequence"], 70)) for row in unique)
    (directory / "representative_sequences.fasta").write_text(fasta + "\n", encoding="utf-8", newline="\n")
    lines = ["GFP reference and representative substitutions (1-based reference numbering)",
             "Rows contain complete sequences. Carets mark substitutions relative to the reference.", ""]
    for start in range(0, len(reference), 60):
        stop = min(start+60, len(reference))
        lines.append(f"Reference interval {start+1}–{stop}")
        for row in unique:
            segment = row["sequence"][start:stop]
            lines.append(f'{row["name"]:24} {segment}')
            marks = "".join("^" if a != b else " " for a, b in zip(reference[start:stop], segment)).rstrip()
            if marks:
                lines.append(" "*25 + marks)
        lines.append("")
    (directory / "representative_sequence_alignment.txt").write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8", newline="\n")
    return unique


def recommendations(records, tables):
    write_tables(tables, {"top20_recommendations_all_methods": records})
    destination = tables / "top20"
    overview = ["# Original Top-20 by method and round", "",
                "Ranks are the locked order. Random records draw order. The measured batch winner may have a different rank.", ""]
    for method, label in zip(METHODS, DISPLAY, strict=True):
        for number in range(1, 4):
            group = [row for row in records if (row["method"], row["round"]) == (method, number)]
            name = f"{method}_round_{number}"
            write_tables(destination, {name: group})
            best = max(group, key=lambda row: row["experimental_fitness"])
            overview += [f"## {label} · Round {number}", "", f"[Complete locked Top-20]({name}.csv)", "",
                         "| Original rank | Substitution | Predicted | Experimental |", "|---:|---|---:|---:|"]
            for row in group[:5]:
                predicted = "NA" if row["predicted_fitness"] is None else f'{row["predicted_fitness"]:.4f}'
                overview.append(f'| {row["rank"]} | `{row["mutant"]}` | {predicted} | {row["experimental_fitness"]:.4f} |')
            overview += ["", f'**Measured batch winner** · `{best["mutant"]}`, locked rank {best["rank"]}, '
                         f'{best["experimental_fitness"]:.4f}.', ""]
    (destination / "round_recommendation_summary.md").write_text("\n".join(overview), encoding="utf-8", newline="\n")


def run(root, source, output):
    root, source, output = (path.resolve() for path in (root, source, output))
    if (not source.is_relative_to(root / "results/evolution") or not output.is_relative_to(root / "results/final_analysis")
            or source.is_relative_to(output) or output.is_relative_to(source)):
        raise ValueError("Input must be a Stage 6 archive and output must be a separate final-analysis directory")
    before = snapshot(source)
    protocol = load_json(source / "experiment_protocol.json")
    encoder, cutoff = load_reference(root)
    reference = encoder.reference
    if len(reference) != 238 or cutoff != protocol["thresholds"]["high"]:
        raise ValueError("Invalid GFP reference or conflicting cutoff")
    initial = load_split(root, "train_initial", encoder)
    pool = load_split(root, "candidate_pool", encoder)
    check_disjoint({"initial": initial, "unlabeled_candidates": pool})
    allowed = {path: file_sha256(root / path) for path in BASE_INPUTS}
    normalized = []
    for path, digest in allowed.items():
        expected = protocol["input_files_sha256"].get(path, digest)
        if expected != digest:
            if not matches_lf_snapshot(root / path, expected):
                raise ValueError(f"Input bytes differ from the Stage 6 locked input {path}")
            normalized.append(path)
    by_id = {row[ID]: row for row in pool}
    records, traces = verify_results(source, protocol, initial, by_id, reference)
    perf = performance_tables(records, protocol)
    compare_saved_metrics(source, perf)
    tables = output / "tables"
    directories = {name: output / name for name in ("figures", "sequences", "case_studies", "agent_decisions")}
    for path in directories.values():
        path.mkdir(parents=True, exist_ok=True)
    earlier = {}
    for stage, arms in HISTORICAL.items():
        earlier[stage] = {}
        for method, path in arms.items():
            allowed[path] = file_sha256(root / path)
            earlier[stage][method] = load_json(root / path)
    hypotheses, utilization, historical_sites = scientific_decisions(source, traces, earlier, records, initial, protocol)
    sites, associations, singles = site_tables(records, initial, pool, reference, protocol["thresholds"], historical_sites)
    annotator = MutationAnnotator(root, reference)
    properties = property_tables(records, annotator)
    seqs = representative_sequences(records, initial, reference, protocol["thresholds"], directories["sequences"])
    recommendations(records, tables)
    cases = build_cases(directories["case_studies"], records, initial, traces, hypotheses,
                        associations, singles, annotator, protocol["thresholds"], source)
    write_tables(tables, perf | sites | properties)
    write_tables(directories["agent_decisions"], {"hypothesis_evolution_table": hypotheses,
                                                  "hypothesis_utilization_summary": utilization})
    figures(directories["figures"], protocol, records, perf, sites, properties, seqs, hypotheses, cases)
    captions(output, perf, sites, properties)
    allowed[STAGE3_SUMMARY] = file_sha256(root / STAGE3_SUMMARY)
    predictor_summary = load_json(root / STAGE3_SUMMARY)
    if predictor_summary["selected_model"] != protocol["model"]["family"]:
        raise ValueError("Saved Stage 3 selected model differs from the formal experiment protocol")
    documentation(output, protocol, records, perf, sites, properties, utilization, predictor_summary)
    after = snapshot(source)
    if after != before:
        changed = sorted(key for key in before.keys() | after.keys() if before.get(key) != after.get(key))
        raise ValueError(f"Stage 6 archive changed during analysis: {changed}")
    summary = {"stage6_integrity": "passed", "stage6_file_count": len(before), "disclosed_experiments": len(records),
               "distinct_variants": len({row[ID] for row in records}), "reference_length": len(reference),
               "thresholds": protocol["thresholds"], "methods": perf["method_performance_summary"],
               "complexity": perf["mutation_complexity_summary"], "agent_decisions": utilization,
               "case_studies": cases, "figure_count": 8, "scope": "offline_only"}
    save_json(output / "analysis_summary.json", summary)
    save_json(output / "analysis_manifest.json", {"stage6_before_and_after_sha256": before, "stage6_unchanged": True,
                                                 "other_input_sha256": allowed, "accepted_crlf_equivalent_inputs": normalized,
                                                 "output_sha256": {
                                                     k:v for k,v in snapshot(output).items() if k != "analysis_manifest.json"},
                                                 "source": source.relative_to(root).as_posix()})
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--input", type=Path, default=Path("results/evolution") / RUN_NAME)
    parser.add_argument("--output", type=Path, default=Path("results/final_analysis") / OUTPUT_NAME)
    args = parser.parse_args()
    root = args.root.resolve()
    try:
        result = run(root, root / args.input, root / args.output)
    except (ValueError, OSError, KeyError) as error:
        parser.exit(1, f"Stage 7 stopped: {error}\n")
    print(f"Verified and analyzed {result['disclosed_experiments']} measurements from {result['distinct_variants']} distinct GFP candidates.")


if __name__ == "__main__":
    main()
