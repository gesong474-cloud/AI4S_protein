"""Compute evidence from the currently observed experiment history."""

from collections import Counter, defaultdict
from itertools import combinations

import numpy as np

from features import ID


def describe(values, cutoff):
    y = np.asarray(values, dtype=float)
    return {
        "n": len(y), "mean": float(y.mean()), "median": float(np.median(y)),
        "min": float(y.min()), "max": float(y.max()),
        "sample_sd": float(y.std(ddof=1)) if len(y) > 1 else None,
        "high_fraction": float(np.mean(y >= cutoff)),
    }


def analyze_history(history, cutoff=2.5, min_support=5):
    if not history or min_support < 2 or not np.isfinite(cutoff):
        raise ValueError("Analysis requires a finite cutoff, nonempty history and min_support >= 2")
    by_count, by_substitution, pairs = defaultdict(list), defaultdict(list), defaultdict(list)
    singles = []
    for row in history:
        count, score = int(row["mutation_count"]), float(row["fitness"])
        changes = tuple(sorted(row["mutant"].split(":"))) if count else ()
        if count != len(changes) or len(set(changes)) != count or not np.isfinite(score):
            raise ValueError(f"Invalid measured observation {row[ID]}")
        by_count[count].append(score)
        for change in changes:
            by_substitution[change].append((count, score))
        for pair in combinations(changes, 2):
            pairs[pair].append(score)
        if count == 1:
            singles.append({"evidence_id": f"single:{row['mutant']}", ID: row[ID],
                            "substitution": row["mutant"], "experimental_fitness": score})
    levels = [float(row["fitness"]) for row in history]
    n_high, n_low = sum(score >= cutoff for score in levels), sum(score < cutoff for score in levels)
    count_sums = {count: sum(values) for count, values in by_count.items()}
    substitutions = []
    for change, observations in sorted(by_substitution.items()):
        present = defaultdict(list)
        for count, score in observations:
            present[count].append(score)
        matched = []
        for count, positives in sorted(present.items()):
            n_with, n_without = len(positives), len(by_count[count]) - len(positives)
            mean_with = sum(positives) / n_with
            mean_without = (count_sums[count] - sum(positives)) / n_without if n_without else None
            adequate = min(n_with, n_without) >= min_support
            matched.append({"mutation_count": count, "n_with": n_with, "n_without": n_without,
                            "mean_with": mean_with, "mean_without": mean_without,
                            "difference": mean_with - mean_without if mean_without is not None else None,
                            "low_support": not adequate})
        supported = [group for group in matched if not group["low_support"]]
        supporting_n = sum(group["n_with"] for group in supported)
        weighted_delta = (sum(group["n_with"] * group["difference"] for group in supported) / supporting_n
                          if supporting_n else None)
        scores = [score for _, score in observations]
        high = sum(score >= cutoff for score in scores)
        substitutions.append({
            "evidence_id": f"sub:{change}", "substitution": change, "position": int(change[1:-1]),
            **describe(scores, cutoff), "frequency_in_high": high / n_high if n_high else None,
            "frequency_in_low": (len(scores) - high) / n_low if n_low else None,
            "low_support": len(scores) < min_support, "matched_low_support": not supported,
            "matched_delta": weighted_delta, "matched_backgrounds": matched,
        })
    cooccurrence = [
        {"evidence_id": f"pair:{'|'.join(pair)}", "substitutions": list(pair),
         **describe(scores, cutoff), "evidence_type": "observed_pair_presence_in_experimental_variants"}
        for pair, scores in sorted(pairs.items()) if len(scores) >= min_support
    ]
    ordered = sorted(history, key=lambda row: (-float(row["fitness"]), row[ID]))
    global_stats = describe(levels, cutoff)
    global_stats["quantiles"] = {str(p): float(np.quantile(levels, p)) for p in
                                (0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99)}
    return {
        "fitness_threshold": cutoff, "min_support": min_support, "global": global_stats,
        "mutation_count_distribution": dict(sorted(Counter(int(row["mutation_count"]) for row in history).items())),
        "by_mutation_count": {count: describe(scores, cutoff) for count, scores in sorted(by_count.items())},
        "top_observed_variants": [
            {"evidence_id": f"observed:{row[ID]}", ID: row[ID], "mutant": row["mutant"],
             "mutation_count": int(row["mutation_count"]), "experimental_fitness": float(row["fitness"])}
            for row in ordered[:20]
        ],
        "independent_single_mutations": sorted(singles, key=lambda row: (-row["experimental_fitness"], row["evidence_id"])),
        "substitution_associations": substitutions,
        "observed_pair_cooccurrences": sorted(cooccurrence, key=lambda row: (-row["n"], row["evidence_id"])),
        "interpretation": {
            "threshold": "ProteinGym assay classification cutoff. A wild-type measurement is unavailable.",
            "matched_delta": "Within exact counts, weighted by exposed counts in strata meeting minimum support in both arms.",
            "associations": "Observational associations can reflect mutational background.",
            "pairs": "Observed pair presence can be in variants carrying other substitutions. Untested designs are hypotheses.",
        },
    }


def prompt_summary(analysis, *, compact=False):
    associations = sorted(
        analysis["substitution_associations"],
        key=lambda row: (row["matched_low_support"], -(row["matched_delta"] or 0), -row["n"], row["evidence_id"]),
    )[:16 if compact else 22]
    negatives = sorted((row for row in analysis["substitution_associations"]
                        if row["matched_delta"] is not None and row["matched_delta"] < 0
                        and row not in associations),
                       key=lambda row: (row["matched_delta"], -row["n"], row["evidence_id"]))[:3 if compact else 4]

    def compact(rows):
        return [{key: row[key] for key in
                 ("evidence_id", "substitution", "position", "n", "mean", "median", "high_fraction",
                  "low_support", "matched_low_support", "matched_delta")} |
                {"matched_sample_sizes": [[group["mutation_count"], group["n_with"], group["n_without"]]
                                          for group in row["matched_backgrounds"] if not group["low_support"]]}
                for row in rows]

    return {
        "global": analysis["global"], "threshold": analysis["fitness_threshold"],
        "min_support": analysis["min_support"],
        "mutation_counts": analysis["mutation_count_distribution"],
        "top": analysis["top_observed_variants"][:12] if compact else analysis["top_observed_variants"],
        "singles": analysis["independent_single_mutations"][:10 if compact else 12],
        "associations": compact(associations),
        "negative_associations": compact(negatives),
        "pairs": analysis["observed_pair_cooccurrences"][:4 if compact else 6],
    }


def evidence_index(summary):
    return {row["evidence_id"]: row for key in ("top", "singles", "associations", "negative_associations", "pairs")
            for row in summary.get(key, [])}
