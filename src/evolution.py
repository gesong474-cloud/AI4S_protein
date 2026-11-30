"""Run independent experimental states through a round-wide selection barrier and durable Oracle receipts."""

import copy
import math
import os
import subprocess
import sys
from dataclasses import dataclass, field
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np

from agent import CRITIC_BATCH_SIZE, MAX_SEARCH_REVISIONS, SELECTION_RULE, fingerprint, ranked, recommend, score_candidates
from data_analyst import analyze_history
from data_processing import file_sha256
from evolution_files import (LOCK_FIELDS, METHODS, atomic_path, exclusive, load_csv, load_json, load_locked,
                             load_receipt, round_path, save_csv, save_json)
from experiment_feedback import CASE_LIMIT, ERROR_CASE_THRESHOLD, analyze_feedback, recent_feedback, variant_feedback
from features import ID, SEQUENCE_FIELDS
from fitness_model import FitnessPredictor
from hypothesis_generator import HYPOTHESIS_OUTPUT_TOKENS
from knowledge_retriever import KnowledgeRetriever
from llm_client import INPUT_LIMIT, MAX_TRIES
from mutation_annotation import KNOWLEDGE_FILES
from mutation_designer import CandidateIndex
from run_agent import DATA_FILES, KNOWLEDGE_PROMPTS, MODEL_PARAMS, PROMPT_FILES
from scientific_critic import CRITIC_OUTPUT_TOKENS

AGENTS = ("llm_agent", "knowledge_agent")
HISTORY_FIELDS = (*SEQUENCE_FIELDS, "fitness")
FORMAT_VERSION = 1
SUPPORT = 5


@dataclass
class EvolutionState:
    method: str
    history: list
    remaining: set
    predictor: FitnessPredictor | None
    current_round: int = 0
    measured_ids: set = field(default_factory=set)
    previous_hypotheses: list = field(default_factory=list)
    previous_search: dict | None = None
    previous_feedback: dict | None = None
    cumulative_budget: int = 0

    @property
    def best(self):
        return max(self.history, key=lambda row: float(row["fitness"]))


def source_digest(root):
    paths = sorted(path for group in ("src", "prompts", "knowledge") for path in (root / group).glob("*")
                   if path.is_file() and path.suffix in {".py", ".txt", ".json"})
    return {path.relative_to(root).as_posix(): file_sha256(path) for path in [*paths, root / "requirements.txt"]}


def make_protocol(initial, root, client, seed, rounds, budget, commit, *, input_paths=DATA_FILES):
    values = np.array([float(row["fitness"]) for row in initial], dtype=np.float64)
    best = max(initial, key=lambda row: float(row["fitness"]))
    config = getattr(client, "_config", None)
    return {
        "format_version": FORMAT_VERSION, "code_commit": commit, "source_files_sha256": source_digest(root),
        "software_versions": {"python": sys.version.split()[0], **{name: version(name) for name in
                              ("numpy", "scipy", "scikit-learn", "joblib", "matplotlib", "biopython", "networkx", "jsonschema")}},
        "input_files_sha256": {name: file_sha256(root / name) for name in input_paths},
        "seed": seed, "rounds": rounds, "budget_per_round": budget, "method_order": list(METHODS),
        "initial_history_size": len(initial), "model": {"family": "ridge", "encoding": "position-major one-hot",
                                                         "parameters": MODEL_PARAMS},
        "llm": {"mode": client.mode, "provider": client.provider, "model": client.model, "temperature": 0,
                "response_format": "json_object", "thinking": "disabled" if client.provider == "api.deepseek.com" else None,
                "prompt_input_bytes": INPUT_LIMIT, "hypothesis_max_tokens": HYPOTHESIS_OUTPUT_TOKENS,
                "critic_max_tokens": CRITIC_OUTPUT_TOKENS,
                "timeout_seconds": config.timeout_seconds if config else None, "max_client_attempts": MAX_TRIES,
                "max_search_revisions": MAX_SEARCH_REVISIONS, "critic_batch_size": CRITIC_BATCH_SIZE,
                "min_matched_support": SUPPORT},
        "thresholds": {"high": 2.5, "elite": float(np.quantile(values, .95, method="linear")),
                       "initial_best": float(values.max()), "initial_mean": float(values.mean()),
                       "initial_best_variant": {ID: best[ID], "mutant": best["mutant"], "fitness": float(best["fitness"])},
                       "elite_definition": "Initial training fitness 95th percentile, linear quantile, inclusive hit",
                       "error_case_absolute_residual": ERROR_CASE_THRESHOLD, "error_case_limit": CASE_LIMIT},
        "random_policy": "PCG64 SeedSequence([seed, 0, round]); sorted remaining IDs, uniform without replacement",
        "selection_rule": SELECTION_RULE,
        "failure_policy": {"initial_hypothesis_error": "Model-only full round fallback",
                           "search_shortfall": "Keep validated matches, fill remaining slots with model-only fallback",
                           "critic_error": "Keep deterministically verified locked recommendations and record missing reviews",
                           "interrupted_locked_selection": "Keep immutable list and mark any missing review as incomplete",
                           "oracle_recovery": "Reuse the atomic method-round receipt without charging the budget again"},
        "oracle_protocol": "Lock all four lists first; child process opens protected labels and commits one selected-only receipt per method-round",
    }


def select_random(remaining, seed, number, budget):
    rng = np.random.default_rng(np.random.SeedSequence([seed, 0, number]))
    keys = sorted(remaining)
    return [keys[i] for i in rng.choice(len(keys), budget, replace=False)]


def initial_state(method, history, index, predictor):
    return EvolutionState(method, [{key: row[key] for key in HISTORY_FIELDS} for row in history], set(index.rows),
                          predictor if method != "random" else None, measured_ids={row[ID] for row in history})


def state_metadata(state):
    return {"history_count": len(state.history), "remaining_count": len(state.remaining),
            "remaining_ids_sha256": fingerprint(state.remaining), "cumulative_budget": state.cumulative_budget,
            "best_observed_fitness": float(state.best["fitness"]), "best_observed_id": state.best[ID]}


def persist_state(directory, state, extra):
    history_path = directory / "updated_history.csv"
    save_csv(history_path, HISTORY_FIELDS, state.history)
    model_path = directory / "predictor.joblib"
    if state.predictor is not None:
        with atomic_path(model_path) as target:
            state.predictor.save(target)
    summary = {"method": state.method, "round": state.current_round, **state_metadata(state),
               "history_sha256": file_sha256(history_path),
               "predictor_sha256": file_sha256(model_path) if state.predictor is not None else None, **extra}
    save_json(directory / "round_summary.json", summary)
    return summary


def verify_state(directory, state):
    stored = load_json(directory / "round_summary.json")
    path = directory / "updated_history.csv"
    if (stored["method"] != state.method or stored["round"] != state.current_round
            or any(stored[key] != value for key, value in state_metadata(state).items())
            or stored["history_sha256"] != file_sha256(path) or load_csv(path, HISTORY_FIELDS) != state.history):
        raise ValueError(f"State checkpoint disagrees with replay: {state.method} round {state.current_round}")
    if state.predictor is not None:
        model_path = directory / "predictor.joblib"
        if stored["predictor_sha256"] != file_sha256(model_path):
            raise ValueError("Checkpoint predictor hash mismatch")
        reference = state.predictor.encoder.reference
        state.predictor = FitnessPredictor.load(model_path)
        if (state.predictor.model_name != "ridge" or state.predictor.params != MODEL_PARAMS
                or state.predictor.encoder.reference != reference):
            raise ValueError("Checkpoint predictor does not match locked Ridge")
    return stored


def lock_recommendations(output, directory, state, number, rows, trace, index, protocol):
    if (directory / "recommendation_manifest.json").exists():
        raise ValueError("Refusing to overwrite a locked recommendation")
    records = []
    for rank, row in enumerate(rows, start=1):
        source = row["selection_source"]
        record = {"rank": rank, **{key: row[key] for key in (ID, "mutant", "sequence", "mutation_count",
                                                             "predicted_fitness", "selection_source")},
                  "hypothesis_ids": row.get("matched_hypothesis_ids", []), "strategies": row.get("matched_strategies", [])}
        key = record[ID]
        if key not in state.remaining or any(str(record[f]) != index.rows[key][f] for f in ("mutant", "sequence", "mutation_count")):
            raise ValueError("Recommendation fails unmeasured candidate integrity checks")
        prediction = record["predicted_fitness"]
        if state.method == "random":
            valid = prediction is None and source == "random"
        else:
            valid = prediction is not None and math.isfinite(prediction) and source in (
                {"model_only"} if state.method == "model_only" else {"hypothesis", "fallback"})
        if not valid:
            raise ValueError("Unexpected recommendation score or provenance")
        records.append(record)
    ids = [row[ID] for row in records]
    if len(records) != protocol["budget_per_round"] or len(set(ids)) != len(ids):
        raise ValueError("Cannot lock a list with incorrect budget or duplicate candidates")
    prior = load_json(round_path(output, state.method, number - 1) / "round_summary.json")
    selection = directory / "selection_trace.json"
    table = directory / "locked_recommendations.csv"
    save_json(selection, trace)
    save_csv(table, LOCK_FIELDS, records)
    save_json(directory / "recommendation_manifest.json", {
        "method": state.method, "round": number, "count": len(ids), "variant_ids": ids,
        "protocol_sha256": file_sha256(output / "experiment_protocol.json"), "recommendation_sha256": file_sha256(table),
        "selection_sha256": file_sha256(selection), "previous_history_sha256": prior["history_sha256"],
        "previous_predictor_sha256": prior["predictor_sha256"], "remaining_ids_sha256": prior["remaining_ids_sha256"],
    })


def recovered_lock(output, state, number, index, protocol):
    rows, manifest = load_locked(output, state.method, number, protocol)
    prior = load_json(round_path(output, state.method, number - 1) / "round_summary.json")
    if (any(manifest[f"previous_{key}"] != prior[key] for key in ("history_sha256", "predictor_sha256"))
            or manifest["remaining_ids_sha256"] != prior["remaining_ids_sha256"]
            or any(row[ID] not in state.remaining or any(row[key] != index.rows[row[ID]][key]
                                                       for key in ("mutant", "sequence", "mutation_count")) for row in rows)):
        raise ValueError("Locked recommendations do not agree with the previous state and remaining pool")
    return rows, manifest


def agent_calls(directory):
    return [call for path in sorted((directory / "api_attempts").glob("*.json")) for call in load_json(path)]


def prepare_selection(output, state, number, index, root, reference, client, protocol):
    directory = round_path(output, state.method, number)
    if (directory / "recommendation_manifest.json").exists():
        recovered_lock(output, state, number, index, protocol)
        if state.method in AGENTS and not (directory / "agent_trace.json").exists():
            trace = load_json(directory / "selection_trace.json")
            save_json(directory / "agent_trace.json", {**trace, "critic_status": "critic_incomplete", "llm_calls": agent_calls(directory),
                                                      "recovery": "Retained locked candidates after interrupted selection or review"})
        return
    budget = protocol["budget_per_round"]
    if len(state.remaining) < budget:
        raise ValueError("Too few eligible variants for the full locked budget")
    trace = {"method": state.method, "round": number}
    started = perf_counter()
    if state.method == "random":
        choices = select_random(state.remaining, protocol["seed"], number, budget)
        selected = [{**index.rows[key], "predicted_fitness": None, "selection_source": "random"} for key in choices]
    elif state.method == "model_only":
        selected = ranked(score_candidates(state.remaining, index, {}, state.predictor, "model_only"))[:budget]
    else:
        knowledge = KnowledgeRetriever(root, reference) if state.method == "knowledge_agent" else None
        prompts = {phase: (root / path).read_text(encoding="utf-8") for phase, path in PROMPT_FILES.items()}
        if knowledge is not None:
            for phase, path in KNOWLEDGE_PROMPTS.items():
                prompts[phase] += "\n\n" + (root / path).read_text(encoding="utf-8")
        memory = (recent_feedback(state.previous_feedback, state.previous_hypotheses, state.previous_search, state.best)
                  if number > 1 else None)
        path = directory / "api_attempts"
        call_path = path / f"attempt_{len(list(path.glob('*.json'))) + 1:03d}.json"
        calls = []

        def log(call):
            calls.append(call)
            save_json(call_path, calls)

        def lock(selected, current_trace):
            current_trace["selection_seconds"] = perf_counter() - started
            lock_recommendations(output, directory, state, number, selected, current_trace, index, protocol)

        client.on_call = log
        try:
            recommend(state.history, [index.rows[key] for key in sorted(state.remaining)], state.predictor,
                      k=budget, reference=reference, cutoff=protocol["thresholds"]["high"], client=client, prompts=prompts,
                      min_support=SUPPORT, trace=trace, knowledge=knowledge, round_id=number, feedback=memory, on_selection=lock)
        finally:
            client.on_call = None
        save_json(directory / "agent_trace.json", {**trace, "llm_calls": agent_calls(directory),
                                                  "elapsed_seconds": perf_counter() - started})
        return
    trace.update(selection_seconds=perf_counter() - started,
                 search_summary={"usable_pool_size": len(state.remaining), "attempts": [], "coverage_fraction": None,
                                 "total_scored": 0 if state.method == "random" else len(state.remaining),
                                 "fallback": {"selected": 0}})
    lock_recommendations(output, directory, state, number, selected, trace, index, protocol)


def oracle_subprocess(root, output, method, number):
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith("LLM_")}
    result = subprocess.run([sys.executable, str(Path(__file__).with_name("oracle.py")), "--root", str(root),
                             "--output", str(output), "--method", method, "--round", str(number)],
                            env=env, text=True, capture_output=True, check=False)
    if result.returncode or result.stdout.strip() not in {"new_receipt", "existing_receipt"}:
        raise RuntimeError(result.stderr.strip() or "Oracle subprocess did not return a receipt status")
    return result.stdout.strip()


def apply_observations(state, receipts, index):
    for row in receipts:
        key = row[ID]
        if key in state.measured_ids or key not in state.remaining:
            raise ValueError("A receipt repeats an already paid experiment or contains an ineligible ID")
        state.history.append({**index.rows[key], "fitness": row["fitness"]})
        state.remaining.remove(key)
        state.measured_ids.add(key)
    state.cumulative_budget += len(receipts)
    state.current_round += 1


def advance(output, root, state, number, index, reference, protocol):
    directory = round_path(output, state.method, number)
    locked, manifest = recovered_lock(output, state, number, index, protocol)
    start = perf_counter()
    trace = load_json(directory / "selection_trace.json")
    search = trace["search_summary"]
    hypotheses = search["attempts"][-1]["validated_hypotheses"] if search["attempts"] else []
    prior_best = float(state.best["fitness"])
    receipt = directory / "oracle_results.csv"
    completed = (directory / "round_summary.json").exists()
    receipt_status = "checkpoint_replay" if completed else oracle_subprocess(root, output, state.method, number)
    receipts = load_receipt(receipt, state.method, number, manifest)
    rows = variant_feedback(locked, receipts, state.method, number, protocol["thresholds"]["high"])
    feedback = analyze_feedback(rows, hypotheses, search, prior_best, protocol["thresholds"])
    apply_observations(state, receipts, index)
    if (state.cumulative_budget != number * protocol["budget_per_round"]
            or len(state.history) != protocol["initial_history_size"] + state.cumulative_budget
            or len(state.remaining) != len(index.rows) - state.cumulative_budget):
        raise ValueError("Post-Oracle state snapshots disagree with prescribed counts")
    state.previous_hypotheses, state.previous_search, state.previous_feedback = hypotheses, search, feedback
    if completed:
        stored = verify_state(directory, state)
        if (stored["receipt_sha256"] != file_sha256(receipt)
                or load_json(directory / "experimental_feedback.json") != feedback):
            raise ValueError("Completed round differs from the saved Oracle receipt or feedback")
        return
    save_json(directory / "experimental_feedback.json", feedback)
    fit_start = perf_counter()
    if state.predictor is not None:
        state.predictor = FitnessPredictor("ridge", reference, MODEL_PARAMS).fit(state.history)
    fit_seconds = perf_counter() - fit_start if state.predictor is not None else None
    if state.method == "knowledge_agent":
        retrieval = KnowledgeRetriever(root, reference)
        retrieval.bind_history(state.history, analyze_history(state.history, protocol["thresholds"]["high"], SUPPORT))
        save_json(directory / "knowledge_graph_summary.json", {
            "before": trace["knowledge_graph_summary"], "after": {"history_size": len(state.history),
            "nodes": retrieval.graph.number_of_nodes(), "edges": retrieval.graph.number_of_edges()},
        })
    persist_state(directory, state, {"receipt_status": receipt_status, "receipt_sha256": file_sha256(receipt),
                                    "fit_seconds": fit_seconds, "post_lock_seconds": perf_counter() - start,
                                    "previous_predictor_sha256": manifest["previous_predictor_sha256"]})


def run_evolution(root, output, history, pool, predictor, reference, client, protocol):
    """Run or replay checkpoints. The label store is never read in this process."""
    with exclusive(output / ".evolution.lock"):
        path = output / "experiment_protocol.json"
        if path.exists():
            saved = load_json(path)
            if any(saved[key] != value for key, value in protocol.items() if key != "code_commit"):
                raise ValueError("Current configuration, inputs or source hashes differ from the locked protocol")
            protocol = saved
        else:
            if any(item.name != ".evolution.lock" for item in output.iterdir()):
                raise ValueError("A new experiment requires a new or empty output directory")
            save_json(path, protocol)
        if (protocol["initial_history_size"] != len(history) or protocol["thresholds"]["high"] != 2.5
                or tuple(protocol["method_order"]) != METHODS or not 1 <= protocol["budget_per_round"] <= 20):
            raise ValueError("Invalid experiment protocol")
        index = CandidateIndex(pool, history, reference)
        if index.excluded_measured or len(index.rows) < protocol["rounds"] * protocol["budget_per_round"]:
            raise ValueError("Initial history overlaps the pool or the budget is infeasible")
        states = {}
        for method in METHODS:
            state = initial_state(method, history, index, copy.deepcopy(predictor) if method != "random" else None)
            directory = round_path(output, method, 0)
            if (directory / "round_summary.json").exists():
                verify_state(directory, state)
            else:
                persist_state(directory, state, {})
            states[method] = state
        for number in range(1, protocol["rounds"] + 1):
            for method in METHODS:
                try:
                    prepare_selection(output, states[method], number, index, root, reference, client, protocol)
                except Exception as error:
                    record_error(output, method, number, "selection", error)
                    raise
            for method in METHODS:
                try:
                    advance(output, root, states[method], number, index, reference, protocol)
                except Exception as error:
                    record_error(output, method, number, "post_lock", error)
                    raise
        return states


def record_error(output, method, number, phase, error):
    directory = output / "technical_errors"
    index = len(list(directory.glob("*.json"))) + 1
    save_json(directory / f"error_{index:03d}.json", {"method": method, "round": number, "phase": phase,
                                                      "type": type(error).__name__, "error": str(error)})
