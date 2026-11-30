"""Descriptive statistics for the frozen GFP benchmark."""

from collections import Counter, defaultdict
from itertools import combinations
from statistics import mean, median, stdev

import numpy as np

from data_analyst import analyze_history
from evolution_files import METHODS
from features import ID
from mutation_annotation import SPECIAL
from mutation_designer import hamming_distance, substitution_fields

DISPLAY = dict(zip(METHODS, ("Random", "Model-only", "Standard LLM", "Knowledge-enhanced LLM")))
COLORS = dict(zip(METHODS, ("#4b7954", "#78588b", "#266794", "#a44931")))
GROUPS = ("Single", "Double", "Multiple")
LOW_BACKGROUND = 20
MIN_EXPERIMENTAL_SUPPORT = 5
WATCH_SITES = (38, 39, 146, 156, 158, 163, 171, 175, 184)


def fraction(n, denominator):
    return n / denominator if denominator else None


def summarize(rows, thresholds):
    scores = [row["experimental_fitness"] for row in rows]
    errors = [row["residual"] for row in rows if row["residual"] is not None]
    n = len(scores)
    high = sum(x >= thresholds["high"] for x in scores)
    elite = sum(x >= thresholds["elite"] for x in scores)
    return {
        "n": n, "mean": mean(scores) if n else None, "median": median(scores) if n else None,
        "min": min(scores) if n else None, "max": max(scores) if n else None,
        "sample_sd": stdev(scores) if n > 1 else None, "high_count": high, "high_rate": fraction(high, n),
        "elite_count": elite, "elite_rate": fraction(elite, n),
        "exceeding_initial_best": sum(x > thresholds["initial_best"] for x in scores),
        "prediction_n": len(errors), "mae": mean(map(abs, errors)) if errors else None,
        "rmse": float(np.sqrt(mean(x*x for x in errors))) if errors else None,
    }


def complexity(count):
    if not 1 <= count <= 15:
        raise ValueError(f"Unsupported mutation count {count}")
    return GROUPS[min(count, 3) - 1]


def performance_tables(records, protocol):
    thresholds = protocol["thresholds"]
    initial = thresholds["initial_best"]
    method_rows, rounds, curves, distributions, complex_rows, exact_rows, pairwise = ([] for _ in range(7))
    methods = {method: [row for row in records if row["method"] == method] for method in METHODS}
    for method, rows in methods.items():
        header = {"method": method}
        best, cumulative = initial, []
        curves.append({**header, "round": 0, **summarize([], thresholds), "best_observed": initial, "improvement": 0.0})
        for number in range(1, protocol["rounds"] + 1):
            batch = [row for row in rows if row["round"] == number]
            stats = summarize(batch, thresholds)
            new_best_count = sum(row["experimental_fitness"] > best for row in batch)
            best = max(best, stats["max"])
            rounds.append({**header, "round": number, **stats,
                           "exceeding_previous_cumulative_best": new_best_count, "best_observed": best})
            cumulative.extend(batch)
            curves.append({**header, "round": number, **summarize(cumulative, thresholds),
                           "best_observed": best, "improvement": best - initial})
        stats = summarize(rows, thresholds)
        method_rows.append({**header, **stats, "best_observed": best, "improvement": best - initial})
        scores = [row["experimental_fitness"] for row in rows]
        distributions.append({**header, **stats, **{f"p{q}": float(np.percentile(scores, q)) for q in (5, 25, 50, 75, 95)}})
        for label in GROUPS:
            group = [row for row in rows if complexity(row["mutation_count"]) == label]
            complex_rows.append({**header, "complexity": label, "fraction": len(group)/len(rows),
                                 "small_sample": len(group) < MIN_EXPERIMENTAL_SUPPORT, **summarize(group, thresholds)})
        for count in range(1, 16):
            group = [row for row in rows if row["mutation_count"] == count]
            exact_rows.append({**header, "mutation_count": count, "fraction": len(group)/len(rows),
                               "small_sample": len(group) < MIN_EXPERIMENTAL_SUPPORT, **summarize(group, thresholds)})
    by_method = {row["method"]: row for row in method_rows}
    for a, b in combinations(METHODS, 2):
        left, right = by_method[a], by_method[b]
        ia, ib = ({r[ID] for r in methods[method]} for method in (a, b))
        diff = right["elite_count"] - left["elite_count"]
        pairwise.append({"method_a": a, "method_b": b, "mean_difference_b_minus_a": right["mean"] - left["mean"],
                         "max_difference_b_minus_a": right["max"] - left["max"], "elite_count_difference": diff,
                         "elite_hit_rate_difference_pp": 100*(right["elite_rate"] - left["elite_rate"]),
                         "relative_elite_count_difference": fraction(diff, left["elite_count"]),
                         "overlap": len(ia & ib), "jaccard": fraction(len(ia & ib), len(ia | ib))})
    return dict(zip(("method_performance_summary", "round_performance_summary", "cumulative_performance_summary",
                     "fitness_distribution_summary", "mutation_complexity_summary", "exact_mutation_count_summary",
                     "pairwise_method_comparison"), (method_rows, rounds, curves, distributions, complex_rows,
                                                    exact_rows, pairwise), strict=True))


def mutation_tokens(mutant, reference):
    tokens = tuple(mutant.split(":")) if mutant else ()
    positions = tuple(substitution_fields(token, reference)[1] for token in tokens)
    if len(set(positions)) != len(positions):
        raise ValueError(f"Repeated mutation position in {mutant}")
    return tokens, positions


def count_mutations(rows, reference):
    sites, tokens, strata = Counter(), Counter(), defaultdict(Counter)
    n_by_count = Counter()
    for row in rows:
        changes, positions = mutation_tokens(row["mutant"], reference)
        count = int(row["mutation_count"])
        if len(positions) != count:
            raise ValueError(f"Wrong mutation count for {row[ID]}")
        n_by_count[count] += 1
        sites.update(positions)
        tokens.update(changes)
        strata[count].update(positions)
    return sites, tokens, strata, n_by_count


def adjusted_background(position, strata, pool_counts, recommended_counts):
    n = sum(recommended_counts.values())
    if any(not pool_counts[count] for count in recommended_counts):
        raise ValueError("The candidate pool is missing a selected exact count stratum")
    return fraction(sum(weight * strata[count][position] / pool_counts[count]
                        for count, weight in recommended_counts.items()), n)


def site_tables(records, initial, pool, reference, thresholds, hypotheses):
    frequencies, round_freq, substitutions, raw, adjusted, evidence, substitution_evidence = ([] for _ in range(7))
    bg, _, strata, bg_counts = count_mutations(pool, reference)
    groups = [("initial", "initial", None, initial), ("candidate_pool", "candidate_pool", None, pool)]
    groups.extend((method, scope, round_id, items)
                  for method in METHODS for scope, round_id, items in (
                      [("all", None, [r for r in records if r["method"] == method]),
                       ("elite", None, [r for r in records if r["method"] == method and r["elite_hit"]])]
                      + [("round", n, [r for r in records if r["method"] == method and r["round"] == n])
                         for n in sorted({r["round"] for r in records})]))
    initial_analysis = analyze_history(initial, thresholds["high"], MIN_EXPERIMENTAL_SUPPORT)
    assoc = {row["substitution"]: row for row in initial_analysis["substitution_associations"]}
    singles = {row["substitution"]: row["experimental_fitness"] for row in initial_analysis["independent_single_mutations"]}
    positions = range(1, len(reference)+1)
    initial_site_counts = count_mutations(initial, reference)[0]
    initial_by_count, initial_by_site_count = defaultdict(list), defaultdict(list)
    for row in initial:
        count, score = int(row["mutation_count"]), float(row["fitness"])
        initial_by_count[count].append(score)
        for pos in mutation_tokens(row["mutant"], reference)[1]:
            initial_by_site_count[pos, count].append(score)
    initial_sums = {count: sum(values) for count, values in initial_by_count.items()}
    for method, scope, number, rows in groups:
        counts, change_counts, _, counts_by_complexity = count_mutations(rows, reference)
        n = len(rows)
        label = {"method": method, "scope": scope, "round": number}
        position_rows = [{**label, "position": pos, "wt": reference[pos-1], "variant_count": counts[pos],
                          "group_variants": n, "variant_frequency": fraction(counts[pos], n)} for pos in positions]
        (round_freq if scope == "round" else frequencies).extend(position_rows)
        events = sum(change_counts.values())
        for token, count in sorted(change_counts.items()):
            substitutions.append({**label, "substitution": token, "position": int(token[1:-1]), "event_count": count,
                                  "group_variants": n, "group_events": events, "variant_frequency": fraction(count, n),
                                  "event_frequency": fraction(count, events)})
        if scope != "all":
            continue
        method_adjustments = []
        for row in position_rows:
            pos, rate = row["position"], row["variant_frequency"]
            bg_rate = bg[pos]/len(pool)
            shared = {**row, "candidate_count": bg[pos], "candidate_n": len(pool), "candidate_frequency": bg_rate,
                      "low_background_support": bg[pos] < LOW_BACKGROUND}
            raw.append({**shared, "enrichment": fraction(rate, bg_rate)})
            expected = adjusted_background(pos, strata, bg_counts, counts_by_complexity)
            corrected = {**shared, "expected_frequency": expected,
                         "adjusted_enrichment": fraction(rate, expected),
                         "adjusted_expected_variant_count": n*expected,
                         "weighted_strata_support": sum(strata[count][pos] for count in counts_by_complexity),
                         "low_adjusted_support": sum(strata[count][pos] for count in counts_by_complexity) < LOW_BACKGROUND}
            adjusted.append(corrected)
            method_adjustments.append(corrected)
        frequent = sorted(positions, key=lambda pos: (-counts[pos], pos))[:5]
        ranked = sorted((r for r in method_adjustments if not r["low_adjusted_support"] and r["variant_count"] >= 3
                         and r["adjusted_enrichment"] is not None and r["adjusted_enrichment"] > 1),
                        key=lambda r: (-r["adjusted_enrichment"], r["position"]))[:5]
        enriched = {r["position"] for r in ranked}
        for pos in sorted(set(WATCH_SITES).intersection(positions) | set(frequent) | enriched):
            selected = [r for r in rows if pos in mutation_tokens(r["mutant"], reference)[1]]
            at_site = sorted((tok for tok in change_counts if int(tok[1:-1]) == pos),
                             key=lambda token: (-change_counts[token], token))
            explicitly = [f'{h["stage"]}/{h["method"]}/{h["hypothesis_id"]}' for h in hypotheses
                          if pos in h["explicit_positions"] and (h["method"] == method or h["stage"] != "Stage 6")]
            parent = [f'{h["stage"]}/{h["method"]}/{h["hypothesis_id"]}' for h in hypotheses
                      if pos in h["parent_positions"] and (h["method"] == method or h["stage"] != "Stage 6")]
            stats = summarize(selected, thresholds)
            matched = []
            for count, all_scores in sorted(initial_by_count.items()):
                exposed = initial_by_site_count[pos, count]
                unexposed = len(all_scores) - len(exposed)
                if min(len(exposed), unexposed) >= MIN_EXPERIMENTAL_SUPPORT:
                    difference = mean(exposed) - (initial_sums[count] - sum(exposed)) / unexposed
                    matched.append({"mutation_count": count, "n_with": len(exposed), "n_without": unexposed,
                                    "difference": difference})
            weighted = fraction(sum(r["n_with"]*r["difference"] for r in matched), sum(r["n_with"] for r in matched))
            evidence.append({**method_adjustments[pos-1], "among_top_frequency": pos in frequent,
                             "among_supported_adjusted_enrichment": pos in enriched,
                             "initial_position_count": initial_site_counts[pos], "initial_site_exact_count_delta": weighted,
                             "initial_site_matched_groups": matched, "recommended_substitutions": at_site,
                             "directly_targeted_hypotheses": sorted(set(explicitly)), "parent_context_hypotheses": sorted(set(parent)),
                             "measured_mean": stats["mean"], "measured_elite_rate": stats["elite_rate"],
                             "has_positive_supported_initial_association": any((assoc.get(t, {}).get("matched_delta") or 0) > 0 for t in at_site),
                             "has_independent_initial_single_evidence": any(t in singles for t in at_site),
                             "selected_independent_single_n": sum(r["mutation_count"] == 1 for r in selected)})
            for token in at_site:
                subset = [r for r in selected if token in r["mutant"].split(":")]
                initial_stats = assoc.get(token, {})
                substitution_evidence.append({"method": method, "position": pos, "substitution": token,
                                              "recommended_count": len(subset), "initial_count": initial_stats.get("n", 0),
                                              "initial_matched_delta": initial_stats.get("matched_delta"),
                                              "initial_matched_groups": initial_stats.get("matched_backgrounds", []),
                                              "initial_independent_single_fitness": singles.get(token),
                                              "independently_measured_selected_fitness": [r["experimental_fitness"] for r in subset if r["mutation_count"] == 1],
                                              **summarize(subset, thresholds)})
    return (dict(zip(("position_frequency_all_methods", "position_frequency_by_round", "substitution_frequency_all_methods",
                      "position_enrichment", "mutation_count_adjusted_enrichment", "prioritized_site_evidence",
                      "prioritized_substitution_evidence"), (frequencies, round_freq, substitutions, raw, adjusted,
                                                            evidence, substitution_evidence), strict=True)), assoc, singles)


def event_metrics(item):
    uncharged = {"neutral"}
    return {"mean_blosum62": item["blosum62"], "positive_blosum62_fraction": item["blosum62"] > 0,
            "zero_blosum62_fraction": item["blosum62"] == 0, "negative_blosum62_fraction": item["blosum62"] < 0,
            "charge_reversal_fraction": item["charge_reversal"],
            "charge_gain_fraction": item["wt_charge"] in uncharged and item["alt_charge"] in {"positive", "negative"},
            "charge_loss_fraction": item["alt_charge"] in uncharged and item["wt_charge"] in {"positive", "negative"},
            "polarity_change_fraction": item["polarity_change"],
            "mean_absolute_hydropathy_change": item["absolute_hydropathy_delta"],
            "mean_absolute_volume_change": item["absolute_volume_delta"],
            "gpc_fraction": any(item[f"involves_{residue}"] for residue in SPECIAL)}


def average_metrics(items, fields):
    return {field: mean(row[field] for row in items) if items else None for field in fields}


def property_tables(records, annotator):
    events, variants, by_method, by_elite, diversity = ([] for _ in range(5))
    for row in records:
        items, _ = annotator.variant(row["mutant"])
        ident = {key: row[key] for key in ("method", "round", ID, "mutant", "experimental_fitness", "elite_hit")}
        metrics = [event_metrics(item) for item in items]
        fields = tuple(metrics[0])
        events.extend({**ident, **item, **metric} for item, metric in zip(items, metrics, strict=True))
        variants.append({**ident, "mutation_count": len(items), **average_metrics(metrics, fields)})
    for method in METHODS:
        for scope in ("all", "elite", "non_elite"):
            chosen = [r for r in variants if r["method"] == method and (scope == "all" or r["elite_hit"] == (scope == "elite"))]
            chosen_events = [r for r in events if r["method"] == method and (scope == "all" or r["elite_hit"] == (scope == "elite"))]
            common = {"method": method, "scope": scope, "variants_n": len(chosen), "substitution_events_n": len(chosen_events)}
            counts = {r[ID]: r["mutation_count"] for r in chosen}
            for weighting, data in (("variant", chosen), ("substitution_event", chosen_events)):
                burdens = [counts[r[ID]] for r in data]
                (by_method if scope == "all" else by_elite).append({**common, "weighting": weighting,
                                                                    "mean_mutation_count": mean(burdens) if burdens else None,
                                                                    **average_metrics(data, fields)})
            selected = {r[ID] for r in chosen}
            sequences = [r["sequence"] for r in records if r["method"] == method and r[ID] in selected]
            distances = [hamming_distance(a, b) for a, b in combinations(sequences, 2)]
            diversity.append({**common, "pairs_n": len(distances), "mean_pairwise_hamming": mean(distances) if distances else None})
    return dict(zip(("mutation_property_annotations", "variant_property_summary", "method_property_comparison",
                     "elite_property_comparison", "sequence_diversity_summary"), (events, variants, by_method,
                                                                                by_elite, diversity), strict=True))
