"""Single-round hypothesis-guided GFP recommendation workflow."""

import hashlib
import json
from collections import Counter
from time import perf_counter

import numpy as np

from data_analyst import analyze_history, evidence_index, prompt_summary
from evaluate_fitness import SEED, tie_priority
from features import ID
from hypothesis_generator import generate_hypotheses
from llm_client import INPUT_LIMIT, LLMError
from mutation_designer import CandidateIndex, merge_and_deduplicate_candidates
from scientific_critic import review_recommendations, validate_recommendations

MAX_SEARCH_REVISIONS = 2
CRITIC_BATCH_SIZE = 10
PREDICTION_FIELDS = (ID, "mutant", "sequence", "mutation_count", "predicted_fitness",
                     "matched_hypothesis_ids", "matched_strategies", "selection_source")
RECOMMENDATION_FIELDS = ("rank", ID, "mutant", "sequence", "mutation_count", "predicted_fitness",
                         "hypothesis_ids", "strategy", "selection_source", "scientific_rationale",
                         "supporting_evidence", "potential_risks", "limitations")
SELECTION_RULE = ("Rank predicted fitness descending, breaking ties by the seed-42 Stage 3 hash of the ID. "
                  "Keep hypothesis-matched slots and fill any shortfall by scoring the remaining pool. "
                  "Order the resulting recommendation set by the same ranking before review.")


def fingerprint(ids):
    return hashlib.sha256("\n".join(sorted(ids)).encode("ascii")).hexdigest()


def encoded_json(data):
    return json.dumps(data, ensure_ascii=True, separators=(",", ":"), sort_keys=True, allow_nan=False).encode("ascii")


def score_candidates(ids, index, matches, predictor, source):
    keys = sorted(ids)
    if not keys:
        return []
    scores = np.asarray(predictor.predict((index.rows[key]["sequence"] for key in keys), batch_size=1024), dtype=float)
    if scores.shape != (len(keys),) or not np.isfinite(scores).all():
        raise ValueError("Predictor must return one finite score per sequence")
    rows = []
    for key, score in zip(keys, scores):
        candidate = index.rows[key]
        provenance = matches.get(key, [])
        rows.append({
            **{field: candidate[field] for field in (ID, "mutant", "sequence", "mutation_count")},
            "predicted_fitness": float(score), "matched_hypothesis_ids": [label for label, _ in provenance],
            "matched_strategies": [strategy for _, strategy in provenance], "selection_source": source,
        })
    return rows


def ranked(rows):
    keys = [row[ID] for row in rows]
    scores = np.array([row["predicted_fitness"] for row in rows], dtype=float)
    indices = np.lexsort((tie_priority(keys, SEED), -scores))
    return [rows[i] for i in indices]


def recommend(history, candidate_pool, predictor, k=20, *, reference, cutoff, client, prompts,
              min_support=5, trace=None, knowledge=None, resume_search=None, round_id=None,
              feedback=None, on_selection=None):
    if not 1 <= k <= 20:
        raise ValueError("k must be in the range 1-20 for one bounded scientific review")
    trace = {} if trace is None else trace
    started = perf_counter()
    index = CandidateIndex(candidate_pool, history, reference)
    trace.update({"seed": SEED, "history_size": len(history), "candidate_pool_size": index.pool_size,
                  "excluded_already_measured": index.excluded_measured, "usable_pool_size": len(index.rows),
                  "selection_rule": SELECTION_RULE})
    if len(index.rows) < k:
        raise ValueError(f"Only {len(index.rows)} unmeasured unique candidates are available for k={k}")
    analysis = analyze_history(history, cutoff, min_support)
    summary = prompt_summary(analysis, compact=round_id is not None)
    evidence = evidence_index(summary)
    if feedback is not None:
        for row in feedback["recent_measurements"]:
            measured = index.history.get(row[ID])
            if (measured is None or measured["mutant"] != row["mutant"]
                    or float(measured["fitness"]) != row["experimental_fitness"]
                    or row["evidence_id"] != f"feedback:R{round_id-1}:{row['rank']:02d}"):
                raise ValueError("Feedback evidence does not belong to the current measured history")
            if row["evidence_id"] in evidence:
                raise ValueError("Duplicate feedback evidence ID")
            evidence[row["evidence_id"]] = row
        trace["recent_experimental_feedback"] = feedback
    trace["llm_input_data_summary"] = summary
    trace["experimental_summary_sha256"] = hashlib.sha256(encoded_json(summary)).hexdigest()
    trace["prompt_input_byte_limit"] = INPUT_LIMIT
    knowledge_packet = None
    if knowledge is not None:
        knowledge.bind_history(history, analysis)
        knowledge_packet = knowledge.for_hypotheses(summary, feedback)
        trace["knowledge_hypothesis_packet"] = knowledge_packet
        trace["knowledge_hypothesis_packet_bytes"] = len(encoded_json(knowledge_packet))
        if round_id is not None:
            trace["knowledge_graph_summary"] = {"nodes": knowledge.graph.number_of_nodes(),
                                                "edges": knowledge.graph.number_of_edges(),
                                                "history_size": len(history)}
    rounds, previous = [], None
    trace["search_attempts"] = rounds
    revision_error = None
    hypotheses, matches = [], {}
    initial_failure = False
    if resume_search is not None:
        rounds.extend(resume_search["attempts"])
        hypotheses = rounds[-1]["validated_hypotheses"]
        matches, counts = merge_and_deduplicate_candidates(hypotheses, index)
        match_counts = lambda rows: [(row["hypothesis_id"], row["matched_count"]) for row in rows]
        if (rounds[-1]["matched_set_sha256"] != fingerprint(matches)
                or match_counts(rounds[-1]["candidate_counts_by_hypothesis"]) != match_counts(counts)):
            raise ValueError("Recovered search does not reproduce the frozen candidate set")
        revision_error = resume_search["revision_error"]
    for attempt in range(MAX_SEARCH_REVISIONS + 1 if resume_search is None else 0):
        try:
            hypotheses = generate_hypotheses(client, prompts["hypotheses"], summary, evidence, index.history,
                                             reference, k, previous, knowledge_packet, round_id=round_id,
                                             feedback=feedback)
        except LLMError as error:
            if not rounds:
                if round_id is None:
                    raise
                initial_failure = True
            revision_error = str(error)
            break
        matches, counts = merge_and_deduplicate_candidates(hypotheses, index)
        report = {"attempt": attempt + 1, "validated_hypotheses": hypotheses,
                  "candidate_counts_by_hypothesis": counts, "deduplicated_matches": len(matches),
                  "coverage_fraction": len(matches) / len(index.rows),
                  "matched_set_sha256": fingerprint(matches),
                  "failure_reason": "fewer than k exact matches" if len(matches) < k else None}
        rounds.append(report)
        if len(matches) >= k:
            break
        previous = {key: report[key] for key in ("candidate_counts_by_hypothesis", "deduplicated_matches", "failure_reason")}
        previous["previous_strategies"] = [
            {key: item[key] for key in ("hypothesis_id", "strategy", "strategy_parameters")} for item in hypotheses]

    score_start = perf_counter()
    predictions = score_candidates(matches, index, matches, predictor, "hypothesis")
    selected = ranked(predictions)[:k]
    fallback = {"triggered": len(selected) < k, "reason": None, "scored": 0, "selected": 0}
    if fallback["triggered"]:
        remaining = set(index.rows) - set(matches)
        rest = score_candidates(remaining, index, matches, predictor, "fallback")
        extra = ranked(rest)[:k-len(selected)]
        selected.extend(extra)
        predictions.extend(rest)
        fallback.update(reason=("Initial hypothesis generation failed" if initial_failure else
                                "Validated hypotheses matched fewer than k after bounded search revisions"),
                        scored=len(rest), selected=len(extra))

    selected = ranked(selected)
    deterministic = validate_recommendations(selected, index, hypotheses, reference, matches, k)
    search_summary = {
        "pool_size": index.pool_size, "excluded_already_measured": index.excluded_measured,
        "usable_pool_size": len(index.rows), "attempts": rounds,
        "deduplicated_matches": len(matches), "coverage_fraction": len(matches) / len(index.rows),
        "search_revisions": max(0, len(rounds) - 1 + int(bool(rounds) and revision_error is not None)),
        "revision_error": revision_error,
        "fallback": fallback, "total_scored": len(predictions), "batch_size": 1024,
        "scoring_and_selection_seconds": perf_counter() - score_start,
    }
    if resume_search is not None:
        for key in ("deduplicated_matches", "search_revisions", "fallback", "total_scored"):
            if search_summary[key] != resume_search[key]:
                raise ValueError(f"Recovered search differs from the frozen {key}")
        search_summary["critic_only_recovery"] = True
    trace.update({"search_summary": search_summary, "deterministic_checks": deterministic})
    if round_id is not None:
        trace["hypothesis_generation_status"] = "failed_fallback" if initial_failure else "validated"
        if on_selection is not None:
            on_selection(selected, trace)
        reviews = []
        trace["critic_batches"] = []
        for first in range(0, len(selected), CRITIC_BATCH_SIZE):
            batch = selected[first:first + CRITIC_BATCH_SIZE]
            packet = knowledge.for_critic(batch, hypotheses) if knowledge is not None else None
            correction = (f"\nReview exactly these {len(batch)} candidates in this batch. Use at most three references "
                          "per list and 180 characters per prose field. Omit numeric fitness claims and substitution "
                          "notation from prose. Use only the evidence IDs allowed for each individual candidate.")
            audit = {"ids": [row[ID] for row in batch], "knowledge_packet": packet}
            try:
                reviews.extend(review_recommendations(client, prompts["critic"] + correction, batch,
                                                       hypotheses, evidence, index, packet, bounded=True))
            except LLMError as error:
                audit.update(status="failed", error=str(error))
            else:
                audit["status"] = "ok"
            trace["critic_batches"].append(audit)
        trace["critic_status"] = ("passed" if len(reviews) == k else
                                  "critic_incomplete" if reviews else "critic_failed")
        return finish_round(selected, reviews, hypotheses, predictions, analysis, search_summary,
                            deterministic, trace, started)
    critic_packet = None
    if knowledge is not None:
        critic_packet = knowledge.for_critic(selected, hypotheses)
        trace["knowledge_critic_packet"] = critic_packet
        trace["knowledge_critic_packet_bytes"] = len(encoded_json(critic_packet))
    if resume_search is None:
        reviews = review_recommendations(client, prompts["critic"], selected, hypotheses, evidence, index, critic_packet)
    else:
        reviews = []
        trace["critic_recovery_batches"] = []
        for first in range(0, len(selected), 10):
            batch = selected[first:first+10]
            packet = knowledge.for_critic(batch, hypotheses) if knowledge is not None else None
            correction = (f"\nReturn exactly {len(batch)} reviews, one for every recommendation in this batch. "
                          "Use at most three references or codes in each list. Keep rationale and risks short. "
                          "Use position numbers and omit mutation notation in free text.")
            trace["critic_recovery_batches"].append({
                "ids": [row[ID] for row in batch], "prompt_suffix": correction, "knowledge_packet": packet,
                "knowledge_packet_bytes": len(encoded_json(packet)) if packet else 0})
            reviews.extend(review_recommendations(
                client, prompts["critic"] + correction, batch, hypotheses, evidence, index, packet))
    return finish_round(selected, reviews, hypotheses, predictions, analysis, search_summary,
                        deterministic, trace, started)


def finish_round(selected, reviews, hypotheses, predictions, analysis, search_summary, deterministic, trace, started):
    recommendations = []
    by_id = {row[ID]: row for row in reviews}
    for rank, row in enumerate(selected, start=1):
        review = by_id.get(row[ID], {})
        recommendations.append({"rank": rank, **{key: row[key] for key in
                               (ID, "mutant", "sequence", "mutation_count", "predicted_fitness", "selection_source")},
                                "hypothesis_ids": row["matched_hypothesis_ids"], "strategy": row["matched_strategies"],
                                **{key: value for key, value in review.items() if key != ID}})
    trace.update({
        "recommendations": [{key: value for key, value in row.items() if key != "sequence"}
                            for row in recommendations],
        "recommended_mutation_counts": dict(sorted(Counter(int(row["mutation_count"]) for row in selected).items())),
        "scientific_reviews": reviews, "elapsed_agent_seconds": perf_counter() - started,
    })
    return {"analysis": analysis, "hypotheses": hypotheses, "search_summary": search_summary,
            "predictions": ranked(predictions), "deterministic_checks": deterministic,
            "reviews": reviews, "recommendations": recommendations}
