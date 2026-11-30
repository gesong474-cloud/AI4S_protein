"""Run and audit a paired single-round GFP knowledge comparison."""

import argparse
import json
import statistics
from collections import Counter
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
from uuid import uuid4

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from dotenv import load_dotenv

from agent import MAX_SEARCH_REVISIONS, SELECTION_RULE
from data_processing import read_csv, write_csv, write_json
from evaluate_fitness import SEED
from features import ID, load_reference, load_split
from hypothesis_generator import HYPOTHESIS_OUTPUT_TOKENS
from knowledge_graph import build_graph, export_graph
from llm_client import APIClient, INPUT_LIMIT, LLMConfig, LLMError, MAX_TRIES, MockClient
from mutation_annotation import MutationAnnotator, SPECIAL, aggregate
from mutation_designer import hamming_distance
from run_agent import DATA_FILES, PROMPT_FILES, run
from scientific_critic import CRITIC_OUTPUT_TOKENS

METHODS = ("standard", "knowledge")
DISPLAY = ("Standard", "Knowledge-enhanced")
COLORS = ("#266794", "#a44931")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    return [row for _, row in read_csv(path)[1]]


def csv(output, name, records):
    fields = tuple(dict.fromkeys(key for row in records for key in row))
    write_csv(output / f"{name}.csv", fields, (
        {key: json.dumps(value, ensure_ascii=False) if isinstance(value, (list, dict)) else value
         for key, value in row.items()} for row in records))


def verify_pair(traces, expected_mode):
    left, right = (traces[name] for name in METHODS)
    for name, trace in traces.items():
        if (trace["mode"] != expected_mode or not trace["status"].startswith("completed")
                or trace["knowledge_enabled"] != (name == "knowledge")):
            raise ValueError("A paired run is incomplete or does not match its assigned mode")
        if expected_mode == "llm" and (trace["model"] != "deepseek-flash"
                or any(call.get("returned_model") != "deepseek-flash" for call in trace["llm_calls"]
                       if call["status"] == "ok")):
            raise ValueError("The live protocol requires deepseek-flash in both arms")
    common = ("seed", "provider", "model", "experimental_summary_sha256", "prompt_input_byte_limit",
              "history_size", "candidate_pool_size", "requested_recommendations", "min_support",
              "predictor", "selection_rule")
    if any(left[key] != right[key] for key in common):
        raise ValueError("The paired runs did not share the declared common inputs or configuration")
    for key in (*DATA_FILES, *PROMPT_FILES.values()):
        if left["input_files_sha256"][key] != right["input_files_sha256"][key]:
            raise ValueError(f"Shared input changed between arms: {key}")
    for trace in (left, right):
        for call in trace["llm_calls"]:
            expected = HYPOTHESIS_OUTPUT_TOKENS if call["phase"] == "hypotheses" else CRITIC_OUTPUT_TOKENS
            if call["temperature"] != 0 or call["max_tokens"] != expected or call["input_bytes"] > INPUT_LIMIT:
                raise ValueError("The recorded API parameters differ from the declared common protocol")
    if "knowledge_hypothesis_packet" in left or "knowledge_critic_packet" in left:
        raise ValueError("The standard arm received a knowledge packet")
    if not right.get("knowledge_hypothesis_packet") or not right.get("knowledge_critic_packet"):
        raise ValueError("The knowledge arm did not log both sent retrieval packets")
    return {key: left[key] for key in common}


def search_rule_signature(hypotheses):
    return sorted(json.dumps({"strategy": h["strategy"], "parameters": {
        key: sorted(value) if isinstance(value, list) else value for key, value in h["strategy_parameters"].items()
    }}, sort_keys=True) for h in hypotheses)


def evaluate_arm(method, directory, annotator):
    recommendations = rows(directory / "recommendations.csv")
    if len(recommendations) != 20 or len({r[ID] for r in recommendations}) != 20:
        raise ValueError(f"Expected 20 unique recommendations for {method}")
    hypotheses = read_json(directory / "hypotheses.json")["hypotheses"]
    search = read_json(directory / "candidate_search_summary.json")
    trace = read_json(directory / "agent_trace.json")
    rule = {h["hypothesis_id"]: h for h in hypotheses}
    predictions = rows(directory / "candidate_predictions.csv")
    for table in (recommendations, predictions):
        if any(key in table[0] for key in ("fitness", "fitness_bin", "experimental_fitness")):
            raise ValueError("Candidate exports contain experimental labels")
    if len(predictions) != search["total_scored"] or len({r[ID] for r in predictions}) != len(predictions):
        raise ValueError("Scored candidate count does not match its trace")
    if {r[ID] for r in recommendations} - {r[ID] for r in predictions}:
        raise ValueError("A recommended candidate was not scored")
    matched_ids = {r[ID] for r in predictions if r["selection_source"] == "hypothesis"}
    if len(matched_ids) != search["deduplicated_matches"]:
        raise ValueError("Hypothesis-matched candidate count does not match its trace")
    counts, pos, substitutions, contributions = Counter(), Counter(), Counter(), Counter()
    annotated, variants, enriched, categories = [], [], [], Counter()
    for row in recommendations:
        items, summary = annotator.variant(row["mutant"])
        if summary["mutation_count"] != int(row["mutation_count"]):
            raise ValueError("Incorrect mutation count on candidate export")
        ids = json.loads(row["hypothesis_ids"])
        contributions.update(ids)
        if any(not rule[label]["exploratory"] for label in ids):
            category = "supported_hypothesis"
        elif ids:
            category = "exploratory_only"
        else:
            category = "fallback_no_hypothesis"
        categories[category] += 1
        base = {"method": method, ID: row[ID], "rank": int(row["rank"])}
        annotated.extend({**base, **item} for item in items)
        variants.append({**base, "mutant": row["mutant"], "evidence_category": category, **summary})
        enriched.append({"method": method, **row, "evidence_category": category})
        counts[int(row["mutation_count"])] += 1
        pos.update(item["position"] for item in items)
        substitutions.update(item["substitution"] for item in items)
    event_metrics = aggregate(annotated)
    event_count = len(annotated)
    event_metrics.update(
        charge_reversal_fraction=event_metrics["charge_reversals"] / event_count,
        polarity_change_fraction=event_metrics["polarity_changes"] / event_count,
        special_residue_fraction=event_metrics["special_residue_substitutions"] / event_count,
        **{f"{residue}_substitution_fraction": sum(x[f"involves_{residue}"] for x in annotated) / event_count
           for residue in SPECIAL})
    variant_metrics = {
        key: statistics.mean(row[key] for row in variants) for key in
        ("mean_blosum62", "fraction_positive_blosum62", "fraction_zero_blosum62",
         "fraction_negative_blosum62", "mean_absolute_hydropathy_change", "mean_absolute_volume_change")}
    variant_metrics.update({f"fraction_with_{key}": sum(row[key] > 0 for row in variants) / len(variants)
                            for key in ("charge_reversals", "polarity_changes", "special_residue_substitutions")})
    per_h = {r["hypothesis_id"]: r for r in search["attempts"][-1]["candidate_counts_by_hypothesis"]}
    hypothesis_rows = [{"method": method, **h, "matched_count": per_h[h["hypothesis_id"]]["matched_count"],
                        "top20_contribution": contributions[h["hypothesis_id"]]} for h in hypotheses]
    scores = [float(row["predicted_fitness"]) for row in recommendations]
    score_by_source = {}
    for source in ("hypothesis", "fallback"):
        selected_scores = [float(row["predicted_fitness"]) for row in recommendations
                           if row["selection_source"] == source]
        if selected_scores:
            score_by_source[source] = {"n": len(selected_scores), "mean": statistics.mean(selected_scores),
                                       "max": max(selected_scores)}
    summary = {
        "recommendations": len(recommendations), "mutation_count_distribution": dict(sorted(counts.items())),
        "mutation_positions": dict(sorted(pos.items())), "substitution_frequencies": dict(sorted(substitutions.items())),
        "predicted_fitness_mean": statistics.mean(scores), "predicted_fitness_max": max(scores),
        "predicted_fitness_by_selection_source": score_by_source,
        "mean_pairwise_hamming": statistics.mean(hamming_distance(a["sequence"], b["sequence"])
                                                 for a, b in combinations(recommendations, 2)),
        "exact_matches": search["deduplicated_matches"], "pool_coverage": search["coverage_fraction"],
        "scored": search["total_scored"], "fallback_selected": search["fallback"]["selected"],
        "search_revisions": search["search_revisions"], "evidence_category_counts": dict(categories),
        "variant_weighted": variant_metrics, "substitution_event_weighted": event_metrics,
        "hypotheses_without_top20": [h["hypothesis_id"] for h in hypotheses if not contributions[h["hypothesis_id"]]],
        "api_calls": trace["real_api_call_count"], "runtime_seconds": trace["elapsed_seconds"],
        "token_usage": {key: sum(item.get("usage", {}).get(key, 0) for item in trace["llm_calls"])
                        for key in ("prompt_tokens", "completion_tokens", "total_tokens")} if trace["mode"] == "llm" else {},
        "call_failures": [x for x in trace["llm_calls"] if x["status"] != "ok"],
        "total_input_bytes_by_call": [x["input_bytes"] for x in trace["llm_calls"]],
    }
    return {"summary": summary, "recommendations": enriched, "mutations": annotated, "variants": variants,
            "hypotheses": hypothesis_rows, "scores": scores, "scored_ids": {r[ID] for r in predictions},
            "matched_ids": matched_ids, "trace": trace}


def knowledge_use(arms):
    standard, knowledge = (arms[name] for name in METHODS)
    hypotheses = knowledge["hypotheses"]
    packet = knowledge["trace"]["knowledge_hypothesis_packet"]
    historical_positive = set(packet["positive_matched_substitutions"])
    citation_counts = Counter(key for h in hypotheses for key in h["knowledge_evidence_ids"])
    conflicts = []
    parent_flags = []
    for token in sorted(historical_positive):
        key = f"mutation_annotation:{token}"
        if key not in packet["mutations"]:
            continue
        fields = dict(zip(packet["mutation_fields"], packet["mutations"][key], strict=True))
        flags = sorted(set(fields["risks"]) - {"pH_or_environment_context"})
        if fields["blosum62"] < 0 or flags:
            involved = [h["hypothesis_id"] for h in hypotheses if key in h["knowledge_evidence_ids"]
                        or token in h["strategy_parameters"].get("preferred_substitutions", [])]
            if involved:
                conflicts.append({"substitution": token, "blosum62": fields["blosum62"],
                                  "chemical_flags": flags, "hypotheses": involved})
    parents = {row[ID]: row for row in knowledge["trace"]["llm_input_data_summary"]["top"]}
    for h in hypotheses:
        for parent_id in h["strategy_parameters"].get("parent_variant_ids", []):
            parent = parents[parent_id]
            for token in parent["mutant"].split(":"):
                key = f"mutation_annotation:{token}"
                if key in packet["mutations"]:
                    fields = dict(zip(packet["mutation_fields"], packet["mutations"][key], strict=True))
                    if fields["risks"]:
                        parent_flags.append({"hypothesis_id": h["hypothesis_id"], "substitution": token,
                                             "parent_id": parent_id, "measured_parent_fitness": parent["experimental_fitness"],
                                             "chemical_flags": fields["risks"]})
    shared = len(standard["scored_ids"] & knowledge["scored_ids"])
    matched_overlap = len(standard["matched_ids"] & knowledge["matched_ids"])
    matched_union = len(standard["matched_ids"] | knowledge["matched_ids"])
    return {
        "hypothesis_rule_counts": dict(Counter(code for h in hypotheses for code in h["applied_rule_ids"])),
        "hypothesis_citation_counts": dict(citation_counts),
        "critic_rule_counts": dict(Counter(code for r in knowledge["trace"]["scientific_reviews"]
                                           for code in r["applied_rule_ids"])),
        "conflicting_positive_association_and_generic_risk": conflicts,
        "measured_parent_chemistry_flags": parent_flags,
        "search_parameter_sets_differ": search_rule_signature(standard["hypotheses"]) != search_rule_signature(hypotheses),
        "matched_candidate_sets_differ": standard["matched_ids"] != knowledge["matched_ids"],
        "shared_hypothesis_matched_candidates": matched_overlap,
        "hypothesis_matched_set_jaccard": matched_overlap / matched_union if matched_union else None,
        "scored_candidate_sets_differ": standard["scored_ids"] != knowledge["scored_ids"],
        "shared_scored_candidates": shared,
        "scored_set_jaccard": shared / len(standard["scored_ids"] | knowledge["scored_ids"]),
        "hypotheses_without_top20": {name: value["summary"]["hypotheses_without_top20"]
                                     for name, value in arms.items()},
        "matches_per_recommendation_budget": {name: value["summary"]["exact_matches"] / 20
                                               for name, value in arms.items()},
        "hypothesis_packet_bytes": knowledge["trace"]["knowledge_hypothesis_packet_bytes"],
        "critic_packet_bytes": knowledge["trace"]["knowledge_critic_packet_bytes"],
        "interpretation": "One paired draw demonstrates use and observed differences only. It does not isolate stochastic "
                          "LLM variation or establish a true fitness gain.",
    }


def figures(arms, graph, output):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.titlesize": 12, "figure.dpi": 120,
                         "savefig.dpi": 300, "savefig.facecolor": "white", "axes.axisbelow": True,
                         "grid.color": "#e4ebef"})
    all_summaries = [arms[method]["summary"] for method in METHODS]

    def plot(title, xlabel, ylabel, size=(7.8, 4.1)):
        fig, ax = plt.subplots(figsize=size, layout="constrained")
        ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
        ax.grid(axis="y", alpha=.75)
        return fig, ax

    def save(fig, suffix):
        fig.savefig(output / f"{suffix}.png")
        plt.close(fig)

    fig, ax = plot("Candidate search coverage", "Agent mode", "Eligible pool matched (%)")
    values = [100 * x["pool_coverage"] for x in all_summaries]
    bars = ax.bar(DISPLAY, values, color=COLORS)
    ax.bar_label(bars, labels=[f"{p:.3f}% ({s['exact_matches']:,})" for p, s in zip(values, all_summaries)],
                 padding=4)
    ax.set_ylim(0, max(values) * 1.22 if max(values) else 1)
    save(fig, "figure_1_search_coverage")

    fig, ax = plot("Mutation count among Top-20 nominations", "Substitutions per variant", "Variant count")
    positions = np.arange(1, 1 + max(max(s["mutation_count_distribution"]) for s in all_summaries))
    for i, summary in enumerate(all_summaries):
        ax.bar(positions + (i-.5)*.35, [summary["mutation_count_distribution"].get(p, 0) for p in positions],
               .34, color=COLORS[i], label=DISPLAY[i])
    ax.set_xticks(positions)
    ax.legend(frameon=False)
    save(fig, "figure_2_mutation_count")

    fig, ax = plot("BLOSUM62 score distribution", "Substitution log-odds score", "Fraction of substitution events")
    normal = [[row["blosum62"] for row in arms[name]["mutations"]] for name in METHODS]
    low, high = min(map(min, normal)), max(map(max, normal))
    bins = np.arange(low - .5, high + 1.5)
    for i, raw in enumerate(normal):
        ax.hist(raw, bins=bins, weights=np.ones(len(raw))/len(raw), label=DISPLAY[i],
                color=COLORS[i], histtype="step", linewidth=2)
    ax.legend(frameon=False)
    save(fig, "figure_3_blosum62")

    fig, ax = plot("Mutation frequency across the GFP reference", "Reference position", "Top-20 variants mutated",
                   (9.3, 4.1))
    length = sum(data["kind"] == "Position" for _, data in graph.nodes(data=True))
    for i, summary in enumerate(all_summaries):
        ax.vlines(np.arange(1, length+1)+(i-.5)*.40, 0,
                  [summary["mutation_positions"].get(p, 0) for p in range(1, length+1)],
                  color=COLORS[i], alpha=.78, label=DISPLAY[i], linewidth=1.3)
    ax.legend(frameon=False)
    save(fig, "figure_4_position_frequency")

    fig, axes = plt.subplots(1, 3, figsize=(10.3, 4.0), layout="constrained")
    for ax, key, title in zip(axes,
                              ("charge_reversal_fraction", "mean_absolute_hydropathy_change", "mean_absolute_volume_change"),
                              ("Charge reversals (%)", "Mean |Δ hydropathy|", "Mean |Δ volume v|")):
        numbers = [s["substitution_event_weighted"][key] for s in all_summaries]
        ax.bar(["Standard", "Knowledge"], [100 * v for v in numbers] if key.endswith("fraction") else numbers,
               color=COLORS)
        ax.set_title(title)
        ax.grid(axis="y")
    fig.suptitle("Chemistry of nominated substitution events", weight="bold")
    save(fig, "figure_5_physicochemical_properties")

    fig, ax = plot("Predicted GFP fitness among the Top-20", "Recommendation rank", "Ridge predicted DMS score")
    for i, method in enumerate(METHODS):
        ax.plot(range(1, 21), arms[method]["scores"], "o-", markersize=3.2, label=DISPLAY[i], color=COLORS[i])
        fallback = [(int(row["rank"]), float(row["predicted_fitness"]))
                    for row in arms[method]["recommendations"] if row["selection_source"] == "fallback"]
        if fallback:
            x, y = zip(*fallback)
            ax.scatter(x, y, marker="s", facecolors="white", edgecolors=COLORS[i], s=25,
                       zorder=3, label=f"{DISPLAY[i]} model-only fallback")
    ax.legend(frameon=False)
    save(fig, "figure_6_predicted_fitness")

    mutation = next(key for key, attrs in graph.nodes(data=True) if attrs["kind"] == "Mutation")
    connected = {mutation, *graph.successors(mutation)}
    variant = next(node for node in graph.predecessors(mutation) if graph.nodes[node]["kind"] == "ObservedVariant")
    connected.add(variant)
    connected.update(node for node in graph.successors(variant) if graph.nodes[node]["kind"] == "ExperimentalObservation")
    connected.add("property:hydropathy")
    subgraph = graph.subgraph(connected)
    fig, ax = plt.subplots(figsize=(10, 5.2), layout="constrained")
    kind_x = {"ObservedVariant": 0, "ExperimentalObservation": 0, "Mutation": 1,
              "AminoAcid": 2, "StatisticalAssociation": 2, "Position": 2, "Property": 3}
    for key in subgraph:
        subgraph.nodes[key]["_example_subset"] = kind_x[subgraph.nodes[key]["kind"]]
    layout = nx.multipartite_layout(subgraph, subset_key="_example_subset", align="vertical", scale=1.1)
    colors = [{"Mutation": "#eec078", "AminoAcid": "#b9dbe8", "ExperimentalObservation": "#a8cca8",
               "ObservedVariant": "#a8cca8"}.get(subgraph.nodes[key]["kind"], "#dce5ef") for key in subgraph]
    labels = {key: subgraph.nodes[key]["label"] for key in subgraph}
    labels[variant] = "Observed\nvariant"
    labels.update({n: "Measured\nfitness" for n in subgraph if subgraph.nodes[n]["kind"] == "ExperimentalObservation"})
    nx.draw_networkx(subgraph, pos=layout, labels=labels, node_color=colors, ax=ax, node_size=2400,
                     font_size=8, arrowsize=15, width=1.05, edge_color="#5f737f")
    edge_labels = {(a,b): data["relation"].replace("_", " ") for a,b,data in subgraph.edges(data=True)}
    nx.draw_networkx_edge_labels(subgraph, layout, edge_labels=edge_labels, font_size=7, ax=ax,
                                 bbox={"alpha": .75, "color": "white", "pad": 1}, rotate=False)
    ax.set_title("Local example from the observed-history knowledge graph", weight="bold")
    ax.margins(.18)
    ax.set_axis_off()
    save(fig, "figure_7_knowledge_graph_example")


def compare(root, pair, directories, mode):
    traces = {name: read_json(path / "agent_trace.json") for name, path in directories.items()}
    shared = verify_pair(traces, mode)
    encoder, _ = load_reference(root)
    annotator = MutationAnnotator(root, encoder.reference)
    arms = {name: evaluate_arm(name, directories[name], annotator) for name in METHODS}
    standard_ids, knowledge_ids = ({r[ID] for r in arms[name]["recommendations"]} for name in METHODS)
    overlap = standard_ids & knowledge_ids
    out = {name: arms[name]["summary"] for name in METHODS}
    use = knowledge_use(arms)
    history = load_split(root, "train_initial", encoder)
    graph = build_graph(annotator, history, read_json(directories["knowledge"] / "data_analysis.json"))
    graph_stats = export_graph(graph, pair)
    csv(pair, "hypotheses_comparison", [row for name in METHODS for row in arms[name]["hypotheses"]])
    csv(pair, "recommendation_comparison", [{**row, "in_both_top20": row[ID] in overlap}
                                            for name in METHODS for row in arms[name]["recommendations"]])
    csv(pair, "variant_property_summary", [row for name in METHODS for row in arms[name]["variants"]])
    csv(pair, "mutation_property_annotations", [row for name in METHODS for row in arms[name]["mutations"]])
    csv(pair, "position_frequency_comparison",
        [{"position": p, **{name: out[name]["mutation_positions"].get(p, 0) for name in METHODS}}
         for p in range(1, encoder.length + 1)])
    write_json(pair / "comparison_summary.json", {
        "mode": mode, "shared_configuration": shared, "arms": out, "graph": graph_stats,
        "top20_overlap": len(overlap), "overlap_ids": sorted(overlap),
        "top20_jaccard": len(overlap) / len(standard_ids | knowledge_ids),
        "denominators": {"variant_weighted": "One weight per nominated variant",
                         "substitution_event_weighted": "One weight per substitution occurrence across nominations",
                         "mean_pairwise_hamming": "All 190 unordered pairs among the 20 full sequences",
                         "position_frequency": "Variant counts per reference position among 20"},
        "limitations": "Observed differences in one paired pass may include LLM variability. Candidate fitness is unknown. "
                       "Pretraining exposure to public GFP information cannot be excluded.",
    })
    write_json(pair / "knowledge_utilization.json", use)
    figures(arms, graph, pair)


def run_pair(root, pair, mode):
    pair.mkdir(parents=True, exist_ok=False)
    run_paths = {}
    if mode == "llm":
        load_dotenv(root / ".env", override=False)
        config = LLMConfig.from_environment()
        if config.model != "deepseek-flash":
            raise ValueError("The paired real protocol requires LLM_MODEL=deepseek-flash")
        make_client = lambda: APIClient(config)
    else:
        make_client = MockClient
    protocol = {"mode": mode, "pair_order": list(METHODS), "k": 20, "seed": SEED, "min_support": 5,
                "temperature": 0, "input_byte_limit": INPUT_LIMIT, "hypothesis_max_tokens": HYPOTHESIS_OUTPUT_TOKENS,
                "critic_max_tokens": CRITIC_OUTPUT_TOKENS, "max_call_attempts": MAX_TRIES,
                "max_search_revisions": MAX_SEARCH_REVISIONS, "selection_rule": SELECTION_RULE,
                "knowledge_scope": "Only the knowledge arm receives the explicit knowledge packets and prompts.",
                "runs": {}}
    write_json(pair / "protocol.json", protocol)
    errors = []
    for name in METHODS:
        arm_out = pair / name
        try:
            result = run(root, make_client(), 20, 5, knowledge_enabled=name == "knowledge", output_base=arm_out)
            run_paths[name] = result
            protocol["runs"][name] = {"status": "completed", "path": result.relative_to(pair).as_posix()}
        except (ValueError, OSError, LLMError) as exc:
            traces = sorted(arm_out.glob("*/agent_trace.json"))
            protocol["runs"][name] = {"status": "failed", "error": str(exc),
                                      "traces": [path.relative_to(pair).as_posix() for path in traces]}
            errors.append(name)
        write_json(pair / "protocol.json", protocol)
    if errors:
        raise ValueError("See the saved protocol and run traces for failed arms: " + ", ".join(errors))
    compare(root, pair, run_paths, mode)


def recover_critic(root, pair, mode):
    path = pair / "protocol.json"
    protocol = read_json(path)
    failed = protocol["runs"]["knowledge"]
    if (protocol["mode"] != mode or protocol["runs"]["standard"]["status"] != "completed"
            or failed["status"] != "failed" or "critic_recovery" in protocol or len(failed["traces"]) != 1):
        raise ValueError("Expected one failed knowledge critic and a completed standard arm")
    prior = pair / failed["traces"][0]
    if mode == "llm":
        load_dotenv(root / ".env", override=False)
        client = APIClient(LLMConfig.from_environment())
    else:
        client = MockClient()
    protocol["critic_recovery"] = {
        "status": "started", "original_failed_run": failed,
        "reason": "Restore frozen nominations and recover only the knowledge critic in batches of ten.",
    }
    write_json(path, protocol)
    try:
        recovered = run(root, client, 20, 5, knowledge_enabled=True, output_base=pair / "knowledge",
                        resume_trace=prior)
    except (OSError, ValueError, LLMError) as exc:
        protocol["critic_recovery"].update(status="failed", error=str(exc))
        write_json(path, protocol)
        raise
    protocol["critic_recovery"]["status"] = "completed"
    protocol["runs"]["knowledge"] = {"status": "completed", "path": recovered.relative_to(pair).as_posix()}
    write_json(path, protocol)
    compare(root, pair, {name: pair / protocol["runs"][name]["path"] for name in METHODS}, mode)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--mode", choices=("mock", "llm"), required=True)
    parser.add_argument("--output", type=Path, help="New comparison directory")
    recovery = parser.add_mutually_exclusive_group()
    recovery.add_argument("--resume-analysis", type=Path, help="Rebuild reports from an existing completed pair")
    recovery.add_argument("--resume-critic", type=Path, help="Recover the failed knowledge critic without resampling hypotheses")
    args = parser.parse_args()
    root = args.root.resolve()
    try:
        if args.resume_critic:
            pair = args.resume_critic.resolve()
            recover_critic(root, pair, args.mode)
        elif args.resume_analysis:
            pair = args.resume_analysis.resolve()
            protocol = read_json(pair / "protocol.json")
            paths = {name: pair / protocol["runs"][name]["path"] for name in METHODS}
            compare(root, pair, paths, args.mode)
        else:
            label = f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{args.mode}-{uuid4().hex[:8]}"
            pair = args.output.resolve() if args.output else root / "results" / "knowledge_comparison" / label
            run_pair(root, pair, args.mode)
    except (ValueError, OSError, LLMError) as exc:
        parser.exit(1, f"Stage 5 {args.mode}: {exc}\n")
    print(f"Stage 5 {args.mode} results: {pair}")


if __name__ == "__main__":
    main()
