"""Create observation-only feedback tied to pre-measurement predictions and hypothesis provenance."""

import json
import math
from collections import Counter

from data_analyst import describe
from features import ID

ERROR_CASE_THRESHOLD = 0.5
CASE_LIMIT = 5
FEEDBACK_FIELDS = ("method", "round", "rank", ID, "mutant", "sequence", "mutation_count",
                   "predicted_fitness", "experimental_fitness", "residual", "absolute_error", "selection_source",
                   "hypothesis_ids", "strategies", "evidence_id")


def variant_feedback(locked, receipts, method, number, high):
    if [row[ID] for row in locked] != [row[ID] for row in receipts]:
        raise ValueError("Oracle observations do not match the locked order")
    result = []
    for row, receipt in zip(locked, receipts, strict=True):
        actual = float(receipt["fitness"])
        prediction = float(row["predicted_fitness"]) if row["predicted_fitness"] not in ("", None) else None
        if not math.isfinite(actual) or (prediction is not None and not math.isfinite(prediction)):
            raise ValueError("Non-finite experimental or predicted fitness")
        if (prediction is None) != (method == "random"):
            raise ValueError("Only Random must have no prediction")
        residual = prediction - actual if prediction is not None else None
        rank = int(row["rank"])
        result.append({"method": method, "round": number, "rank": rank, ID: row[ID], "mutant": row["mutant"],
                       "sequence": row["sequence"], "mutation_count": int(row["mutation_count"]),
                       "predicted_fitness": prediction, "experimental_fitness": actual, "residual": residual,
                       "absolute_error": abs(residual) if residual is not None else None,
                       "selection_source": row["selection_source"], "hypothesis_ids": json.loads(row["hypothesis_ids"]),
                       "strategies": json.loads(row["strategies"]), "evidence_id": f"feedback:R{number}:{rank:02d}"})
    return result


def error_metrics(rows):
    residuals = [row["residual"] for row in rows if row["residual"] is not None]
    n = len(residuals)
    return {"prediction_count": n, "mae": math.fsum(abs(v) for v in residuals) / n if n else None,
            "rmse": math.sqrt(math.fsum(v*v for v in residuals) / n) if n else None}


def performance(rows, high, elite):
    values = [row["experimental_fitness"] for row in rows]
    metrics = describe(values, high) if values else {key: None for key in ("mean", "median", "min", "max",
                                                                          "sample_sd", "high_fraction")}
    elite_count = sum(v >= elite for v in values)
    return {**metrics, "n": len(values), "high_count": sum(v >= high for v in values), "elite_count": elite_count,
            "elite_fraction": elite_count / len(values) if values else None, **error_metrics(rows)}


def analyze_feedback(rows, hypotheses, search, previous_best, thresholds):
    high, elite = thresholds["high"], thresholds["elite"]
    initial = thresholds["initial_best"]
    ordering = sorted(rows, key=lambda row: (-row["experimental_fitness"], row["rank"]))
    new_highs = [row for row in ordering if row["experimental_fitness"] > previous_best]
    low = [row for row in reversed(ordering) if row["experimental_fitness"] < high][:CASE_LIMIT]
    predicted = sorted((row for row in rows if row["residual"] is not None), key=lambda row: row["residual"])
    over = [row for row in reversed(predicted) if row["residual"] >= ERROR_CASE_THRESHOLD][:CASE_LIMIT]
    under = [row for row in predicted if row["residual"] <= -ERROR_CASE_THRESHOLD][:CASE_LIMIT]
    counts = {row["hypothesis_id"]: row["matched_count"] for row in
              (search["attempts"][-1]["candidate_counts_by_hypothesis"] if search.get("attempts") else [])}
    by_hypothesis = []
    for hypothesis in hypotheses:
        key = hypothesis["hypothesis_id"]
        matched = [row for row in rows if key in row["hypothesis_ids"]]
        params = hypothesis["strategy_parameters"]
        tokens = sorted({token for row in matched for token in row["mutant"].split(":")}
                        | set(params.get("preferred_substitutions", [])))
        positions = sorted({int(token[1:-1]) for token in tokens} | set(params.get("target_positions", [])))
        by_hypothesis.append({"hypothesis_id": key, "matched_count": counts[key], "selected_count": len(matched),
                              "evaluated_count": len(matched), "status": "measured" if matched else "unavailable",
                              "associated_substitutions": tokens, "associated_positions": positions,
                              **performance(matched, high, elite)})
    sources = sorted({row["selection_source"] for row in rows} | {"hypothesis", "fallback"})
    return {
        "summary": {**performance(rows, high, elite), "exceeding_previous_best": len(new_highs),
                    "exceeding_initial_best": sum(row["experimental_fitness"] > initial for row in rows),
                    "mutation_count_distribution": {str(count): n for count, n in
                                                    sorted(Counter(row["mutation_count"] for row in rows).items())}},
        "cases": {"best": ordering[0], "above_previous_best": new_highs, "low_fitness": low,
                  "overestimated": over, "underestimated": under,
                  "unmeasured_hypotheses": [row["hypothesis_id"] for row in by_hypothesis if not row["n"]]},
        "hypotheses": by_hypothesis,
        "source_performance": {source: performance([row for row in rows if row["selection_source"] == source],
                                                    high, elite) for source in sources},
        "case_rules": {"low_fitness": "strictly below high-fitness threshold", "minimum_absolute_error": ERROR_CASE_THRESHOLD,
                       "max_rows_per_low_or_error_category": CASE_LIMIT, "hypothesis_sets_may_overlap": True},
        "observations": rows,
    }


def recent_feedback(previous, hypotheses, search, best):
    """Send one method's previous batch with compact, directly citable evidence IDs."""
    cases = previous["cases"]
    fields = ("evidence_id", "rank", ID, "mutant", "mutation_count", "experimental_fitness", "hypothesis_ids",
              "selection_source")
    observations = [{key: row[key] for key in fields} for row in previous["observations"]]
    return {
        "recent_measurements": observations,
        "previous_hypotheses": [{key: item[key] for key in ("hypothesis_id", "hypothesis", "strategy", "strategy_parameters")}
                                for item in hypotheses],
        "representative_successes": list(dict.fromkeys(
            row["evidence_id"] for row in [cases["best"], *cases["above_previous_best"][:2]])),
        "representative_failures": [row["evidence_id"] for row in cases["low_fitness"][:3]],
        "hypothesis_outcomes": [{key: row[key] for key in ("hypothesis_id", "status", "matched_count", "n", "mean", "max",
                                                           "high_fraction", "elite_fraction", "mae")}
                               for row in previous["hypotheses"]],
        "prediction_error_examples": [[row["evidence_id"], row["predicted_fitness"], row["residual"]]
                                      for row in cases["overestimated"][:2] + cases["underestimated"][:2]],
        "search_outcome": {"coverage_fraction": search["coverage_fraction"],
                           "fallback_count": search["fallback"]["selected"], "scored": search["total_scored"]},
        "current_best": {ID: best[ID], "mutant": best["mutant"], "experimental_fitness": float(best["fitness"])},
        "unresolved_hypotheses": cases["unmeasured_hypotheses"],
        "unresolved_question": "Can the proposed substitutions transfer to unmeasured sequence backgrounds?",
    }
