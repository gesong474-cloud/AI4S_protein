"""Summarize only measurements already disclosed through the completed evolution ledger."""

from collections import Counter
from itertools import combinations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from evolution_files import METHODS, RECEIPT_FIELDS, load_json, load_locked, load_receipt, round_path, save_csv, save_json
from experiment_feedback import FEEDBACK_FIELDS, performance
from features import ID
from mutation_designer import hamming_distance

DISPLAY = ("Random", "Model-only", "Standard LLM", "Knowledge-enhanced LLM")
COLORS = ("#4b7954", "#78588b", "#266794", "#a44931")


def plot_report(output, batch, cumulative, observations, source_stats, protocol):
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
    n_rounds = protocol["rounds"]

    def save(fig, filename):
        fig.tight_layout()
        fig.savefig(output / filename, dpi=300, bbox_inches="tight")
        plt.close(fig)

    def trends(ax, rows, key, label, include_initial=False):
        for method, name, color in zip(METHODS, DISPLAY, COLORS, strict=True):
            series = [row for row in rows if row["method"] == method]
            ax.plot([row["round"] for row in series], [row[key] for row in series], label=name, color=color,
                    marker="o", markersize=4, linewidth=1.7)
        ax.set(xlabel="Evolution round", ylabel=label, xticks=range(0 if include_initial else 1, n_rounds + 1))
        ax.grid(axis="y", alpha=.2)

    for file, rows, key, label, headline, initial in (
        ("figure_1_cumulative_best.png", cumulative, "best_observed", "Best observed fitness", "Cumulative best observed fitness", True),
        ("figure_2_round_mean.png", batch, "mean", "Mean experimental fitness", "Mean experimental fitness by round", False),
        ("figure_3_cumulative_elite.png", cumulative, "elite_count", "New elite variants", "Cumulative elite discoveries", True),
    ):
        fig, ax = plt.subplots(figsize=(7.1, 4.1))
        trends(ax, rows, key, label, initial)
        ax.set_title(headline)
        if key == "best_observed":
            ax.axhline(protocol["thresholds"]["initial_best"], color="0.35", linestyle=":", label="Initial best")
        ax.legend(frameon=False)
        save(fig, file)

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.9), sharey=True)
    for ax, key, title in zip(axes, ("high_fraction", "elite_fraction"), ("High-fitness hits", "Elite hits"), strict=True):
        trends(ax, batch, key, "Fraction of measured variants")
        ax.set(title=title, ylim=(-.04, 1.05))
    axes[0].legend(frameon=False, fontsize=8, loc="lower left")
    save(fig, "figure_4_hit_rates.png")

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharex=True, sharey=True)
    scored = [row for row in observations if row["predicted_fitness"] is not None]
    low = min(min(row["experimental_fitness"], row["predicted_fitness"]) for row in scored)
    high = max(max(row["experimental_fitness"], row["predicted_fitness"]) for row in scored)
    for ax, method, name, color in zip(axes, METHODS[1:], DISPLAY[1:], COLORS[1:], strict=True):
        rows = [row for row in scored if row["method"] == method]
        ax.scatter([row["experimental_fitness"] for row in rows], [row["predicted_fitness"] for row in rows],
                   color=color, alpha=.64, s=21, edgecolors="none")
        ax.plot([low, high], [low, high], color="0.35", linestyle=":", linewidth=1)
        ax.set(title=name, xlabel="Experimental fitness")
    axes[0].set_ylabel("Pre-measurement predicted fitness")
    save(fig, "figure_5_predicted_vs_experimental.png")

    fig, ax = plt.subplots(figsize=(7.6, 4.1))
    for i, (method, name, color) in enumerate(zip(METHODS[2:], DISPLAY[2:], COLORS[2:], strict=True)):
        for j, source in enumerate(("hypothesis", "fallback")):
            row = next(r for r in source_stats if r["method"] == method and r["selection_source"] == source)
            x = j + (.20 if i else -.20)
            values = [item["experimental_fitness"] for item in observations
                      if item["method"] == method and item["selection_source"] == source]
            if values:
                jitter = np.linspace(-.08, .08, len(values))
                ax.scatter(x+jitter, sorted(values), color=color, alpha=.40, s=15, edgecolors="none")
                ax.scatter([x], [row["mean"]], color=color, marker="D", s=38, label=name if j == 0 else None)
            else:
                ax.annotate("n=0", (x, .04), xycoords=("data", "axes fraction"), ha="center", color=color)
                if j == 0:
                    ax.scatter([], [], color=color, marker="D", label=name)
    ax.set(xticks=[0, 1], xticklabels=["Hypothesis-guided", "Model fallback"], ylabel="Experimental fitness",
           title="Experimental outcomes by Agent selection source")
    ax.legend(frameon=False)
    save(fig, "figure_6_hypothesis_vs_fallback.png")

    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.8))
    for method, name, color in zip(METHODS[2:], DISPLAY[2:], COLORS[2:], strict=True):
        rows = [row for row in batch if row["method"] == method]
        rounds = [row["round"] for row in rows]
        axes[0].plot(rounds, [100 * row["hypothesis_coverage"] for row in rows], marker="o", label=name, color=color)
        axes[1].plot(rounds, [row["fallback_count"] for row in rows], marker="o", label=name, color=color)
    for ax, ylabel, title in zip(axes, ("Remaining pool matched (%)", "Fallback recommendations"),
                                 ("Hypothesis search coverage", "Model-only fallback"), strict=True):
        ax.set(xlabel="Evolution round", ylabel=ylabel, title=title, xticks=range(1, n_rounds + 1))
        ax.grid(axis="y", alpha=.2)
    axes[0].legend(frameon=False, fontsize=8)
    save(fig, "figure_7_search_coverage_and_fallback.png")


def report(output, *, figures=True):
    protocol = load_json(output / "experiment_protocol.json")
    thresholds = protocol["thresholds"]
    high, elite, initial = (thresholds[key] for key in ("high", "elite", "initial_best"))
    observations, queries, batch, cumulative, errors, hypothesis_stats, fallback, mutations = ([] for _ in range(8))
    decisions, final, round_ids = {}, {}, {}
    for method in METHODS:
        observed = []
        decisions[method] = []
        cumulative.append({"method": method, "round": 0, "best_observed": initial, "improvement": 0.0,
                           "exceeding_initial_best": 0, **performance([], high, elite)})
        for number in range(1, protocol["rounds"] + 1):
            directory = round_path(output, method, number)
            _, manifest = load_locked(output, method, number, protocol)
            queries.extend(load_receipt(directory / "oracle_results.csv", method, number, manifest))
            feedback = load_json(directory / "experimental_feedback.json")
            metrics = feedback["summary"]
            observations.extend(feedback["observations"])
            observed.extend(feedback["observations"])
            round_ids[method, number] = {row[ID] for row in feedback["observations"]}
            checkpoint = load_json(directory / "round_summary.json")
            trace_file = directory / "agent_trace.json"
            trace = load_json(trace_file if trace_file.exists() else directory / "selection_trace.json")
            search, calls = trace["search_summary"], trace.get("llm_calls", [])
            is_agent = method in METHODS[2:]
            sequences = [row["sequence"] for row in feedback["observations"]]
            distances = [hamming_distance(left, right) for left, right in combinations(sequences, 2)]
            selected_source = {"method": method, "round": number}
            batch.append({**selected_source, **metrics, "best_observed": checkpoint["best_observed_fitness"],
                          "hypothesis_coverage": (search["coverage_fraction"] or 0.0) if is_agent else None,
                          "hypothesis_matches": search.get("deduplicated_matches"),
                          "candidates_scored": search["total_scored"], "fallback_count": search["fallback"]["selected"],
                          "fallback_rate": search["fallback"]["selected"] / metrics["n"] if is_agent else None,
                          "mean_pairwise_hamming": float(np.mean(distances)) if distances else None,
                          "llm_calls": len(calls), "api_calls": sum(c["mode"] == "llm" for c in calls),
                          "failed_calls": sum(c["status"] != "ok" for c in calls),
                          "api_errors": sum(c["status"] == "api_error" for c in calls),
                          "retries": sum(c["attempt"] > 1 for c in calls),
                          "tokens": sum(c.get("usage", {}).get("total_tokens", 0) for c in calls),
                          "api_elapsed_seconds": sum(c["elapsed_seconds"] for c in calls if c["mode"] == "llm"),
                          "selection_seconds": trace["selection_seconds"],
                          "pre_oracle_seconds": trace.get("elapsed_seconds", trace["selection_seconds"]),
                          "post_lock_seconds": checkpoint["post_lock_seconds"],
                          "fit_seconds": checkpoint["fit_seconds"], "critic_status": trace.get("critic_status")})
            errors.append({**selected_source, **{key: metrics[key] for key in ("prediction_count", "mae", "rmse")}})
            cumulative.append({**selected_source, "best_observed": checkpoint["best_observed_fitness"],
                               "improvement": checkpoint["best_observed_fitness"] - initial,
                               "exceeding_initial_best": sum(row["experimental_fitness"] > initial for row in observed),
                               **performance(observed, high, elite)})
            fallback.extend({**selected_source, "selection_source": source, **metrics}
                            for source, metrics in feedback["source_performance"].items()
                            if source in {"hypothesis", "fallback"} and is_agent)
            hypothesis_stats.extend({**selected_source, **row} for row in feedback["hypotheses"])
            attempts = search["attempts"]
            if is_agent:
                decisions[method].append({"round": number,
                                          "hypotheses": attempts[-1]["validated_hypotheses"] if attempts else [],
                                          "experimental_outcomes": feedback["hypotheses"],
                                          "hypothesis_generation_status": trace.get("hypothesis_generation_status"),
                                          "revision_error": search.get("revision_error"), "fallback": search["fallback"],
                                          "critic_status": trace.get("critic_status")})
            events = Counter(token for row in feedback["observations"] for token in row["mutant"].split(":"))
            by_position = Counter()
            for token, count in sorted(events.items()):
                by_position[int(token[1:-1])] += count
                mutations.append({**selected_source, "type": "substitution", "mutation": token, "count": count})
            mutations.extend({**selected_source, "type": "position", "mutation": str(pos), "count": count}
                             for pos, count in sorted(by_position.items()))
        for source in ("hypothesis", "fallback") if method in METHODS[2:] else ():
            fallback.append({"method": method, "round": "all", "selection_source": source,
                             **performance([row for row in observed if row["selection_source"] == source], high, elite)})
        final[method] = {**cumulative[-1], "best_new_variant": max(observed, key=lambda row: row["experimental_fitness"]),
                         "scored_over_rounds": sum(row["candidates_scored"] for row in batch if row["method"] == method),
                         "api_calls": sum(row["api_calls"] for row in batch if row["method"] == method),
                         "tokens": sum(row["tokens"] for row in batch if row["method"] == method),
                         "fallback_count": sum(row["fallback_count"] for row in batch if row["method"] == method)}
    overlap = []
    for left, right in combinations(METHODS, 2):
        for number in [*range(1, protocol["rounds"] + 1), "all"]:
            ids = [set().union(*(values for (method, n), values in round_ids.items()
                                 if method == arm and (n == number or number == "all"))) for arm in (left, right)]
            overlap.append({"method_a": left, "method_b": right, "round": number,
                            "overlap": len(ids[0] & ids[1]), "jaccard": len(ids[0] & ids[1])/len(ids[0] | ids[1])})
    if len(queries) != len(METHODS) * protocol["rounds"] * protocol["budget_per_round"] or len(
            {(row["method"], row[ID]) for row in queries}) != len(queries):
        raise ValueError("Summary cannot account for every independent budget charge exactly once")

    for name, records in {"round_metrics": batch, "cumulative_metrics": cumulative, "fallback_performance": fallback,
                          "prediction_error_metrics": errors, "hypothesis_feedback": hypothesis_stats,
                          "mutation_frequency": mutations, "recommendation_overlap": overlap}.items():
        fields = tuple(records[0]) if records else ("method", "round", "hypothesis_id", "status")
        save_csv(output / f"{name}.csv", fields, records)
    save_csv(output / "all_experimental_results.csv", FEEDBACK_FIELDS, observations)
    save_csv(output / "oracle_query_log.csv", RECEIPT_FIELDS, queries)
    save_json(output / "agent_strategy_evolution.json", {key: values for key, values in decisions.items() if values})
    payload = {"status": "completed", "mode": protocol["llm"]["mode"], "thresholds": thresholds,
               "charged_experiments": len(queries), "unique_variant_ids_across_methods": len({r[ID] for r in queries}),
               "methods": final, "technical_errors": [load_json(p) for p in sorted((output / "technical_errors").glob("*.json"))],
               "oracle_integrity": load_json(output / "oracle_integrity.json"),
               "limitations": ["One paired benchmark seed and three rounds.", "Candidate pool is restricted to the legacy experimental library.",
                               "Hypothesis attribution may overlap and model fallback has its own outcome group."]}
    if figures:
        plot_report(output, batch, cumulative, observations, [row for row in fallback if row["round"] == "all"], protocol)
    save_json(output / "evolution_summary.json", payload)
    return payload
