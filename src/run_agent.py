"""Run and persist a real or explicitly mocked single GFP recommendation round."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from dotenv import load_dotenv

from agent import PREDICTION_FIELDS, RECOMMENDATION_FIELDS, recommend
from data_processing import file_sha256, write_csv, write_json
from features import REFERENCE_INPUTS, check_disjoint, load_reference, load_split
from fitness_model import FitnessPredictor
from llm_client import APIClient, LLMConfig, LLMError, MockClient

MODEL_FILE = "models/fitness_predictor.joblib"
MODEL_PARAMS = {"alpha": 10, "solver": "lsqr", "tol": 1e-7, "max_iter": 3000}
DATA_FILES = ("data/splits/train_initial.csv", "data/splits/candidate_pool.csv", *REFERENCE_INPUTS, MODEL_FILE)
PROMPT_FILES = {"hypotheses": "prompts/hypothesis_prompt.txt", "critic": "prompts/critic_prompt.txt"}
KNOWLEDGE_PROMPTS = {"hypotheses": "prompts/knowledge_hypothesis_prompt.txt",
                     "critic": "prompts/knowledge_critic_prompt.txt"}


def load_allowed_inputs(root):
    encoder, cutoff = load_reference(root)
    history = load_split(root, "train_initial", encoder)
    pool = load_split(root, "candidate_pool", encoder)
    check_disjoint({"history": history, "candidate_pool": pool})
    predictor = FitnessPredictor.load(root / MODEL_FILE)
    if (predictor.model_name != "ridge" or predictor.params != MODEL_PARAMS
            or predictor.encoder.reference != encoder.reference):
        raise ValueError("The predictor does not match the locked Stage 3 GFP Ridge configuration")
    return history, pool, predictor, encoder.reference, cutoff


def csv_ready(rows, mode):
    for row in rows:
        yield {"execution_mode": mode, **{
            key: json.dumps(value, ensure_ascii=False) if isinstance(value, list) else value
            for key, value in row.items()}}


def run(root, client, k=20, min_support=5, *, knowledge_enabled=False, output_base=None, resume_trace=None):
    started = perf_counter()
    first_call = len(client.calls)
    run_id = f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{client.mode}-{uuid4().hex[:8]}"
    output = (output_base if output_base is not None else root / "results" / "agent") / run_id
    output.mkdir(parents=True, exist_ok=False)
    trace = {"run_id": run_id, "provider": client.provider, "model": client.model, "mode": client.mode,
             "status": "started", "requested_recommendations": k, "min_support": min_support,
             "knowledge_enabled": knowledge_enabled}
    prior = None
    try:
        inputs = load_allowed_inputs(root)
        history, pool, predictor, reference, cutoff = inputs
        prompts = {phase: (root / path).read_text(encoding="utf-8") for phase, path in PROMPT_FILES.items()}
        file_names = (*DATA_FILES, *PROMPT_FILES.values())
        knowledge = None
        extra_review_fields = ()
        if knowledge_enabled:
            from knowledge_retriever import KnowledgeRetriever
            from mutation_annotation import KNOWLEDGE_FILES
            from scientific_critic import REVIEW_KNOWLEDGE_FIELDS

            knowledge = KnowledgeRetriever(root, reference)
            for phase, path in KNOWLEDGE_PROMPTS.items():
                prompts[phase] += "\n\n" + (root / path).read_text(encoding="utf-8")
            file_names += (*KNOWLEDGE_PROMPTS.values(), *KNOWLEDGE_FILES)
            extra_review_fields = tuple(REVIEW_KNOWLEDGE_FIELDS)
        trace["input_files_sha256"] = {name: file_sha256(root / name) for name in file_names}
        trace["predictor"] = {"family": predictor.model_name, "params": predictor.params}
        if resume_trace is not None:
            candidate = json.loads(resume_trace.read_text(encoding="utf-8"))
            compatible = {
                "status": "failed", "mode": client.mode, "model": client.model, "provider": client.provider,
                "knowledge_enabled": knowledge_enabled, "requested_recommendations": k, "min_support": min_support,
                "input_files_sha256": trace["input_files_sha256"], "predictor": trace["predictor"],
            }
            if (any(candidate.get(key) != value for key, value in compatible.items())
                    or not candidate.get("search_summary")
                    or not candidate.get("error", "").startswith("critic failed")):
                raise ValueError("Only a prior critic failure with identical inputs and a frozen search can be recovered")
            prior = candidate
            trace["critic_recovery_from_run"] = prior["run_id"]
        result = recommend(history, pool, predictor, k, reference=reference, cutoff=cutoff,
                           client=client, prompts=prompts, min_support=min_support, trace=trace, knowledge=knowledge,
                           resume_search=prior["search_summary"] if prior else None)
        for name, data in {
            "data_analysis": result["analysis"],
            "hypotheses": {"mode": client.mode, "hypotheses": result["hypotheses"]},
            "candidate_search_summary": {"mode": client.mode, **result["search_summary"]},
            "scientific_review": {"mode": client.mode, "deterministic_checks": result["deterministic_checks"],
                                  "reviews": result["reviews"]},
        }.items():
            write_json(output / f"{name}.json", data)
        write_csv(output / "candidate_predictions.csv", (*PREDICTION_FIELDS, "execution_mode"),
                  csv_ready(result["predictions"], client.mode))
        write_csv(output / "recommendations.csv", (*RECOMMENDATION_FIELDS, *extra_review_fields, "execution_mode"),
                  csv_ready(result["recommendations"], client.mode))
        trace["status"] = "completed_with_fallback" if result["search_summary"]["fallback"]["triggered"] else "completed"
    except (OSError, ValueError, LLMError) as error:
        trace.update(status="failed", error=str(error))
        raise
    finally:
        calls = client.calls[first_call:]
        if prior:
            calls = [*prior["llm_calls"], *({**call, "critic_recovery": True} for call in calls)]
        trace.update({"llm_calls": calls, "model_call_count": len(calls),
                      "real_api_call_count": len(calls) if client.mode == "llm" else 0,
                      "elapsed_seconds": perf_counter() - started + (prior["elapsed_seconds"] if prior else 0)})
        write_json(output / "agent_trace.json", trace)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--mode", choices=("llm", "mock"), required=True)
    parser.add_argument("--k", type=int, default=20)
    parser.add_argument("--min-support", type=int, default=5)
    parser.add_argument("--knowledge", action="store_true", help="Enable explicit Stage 5 knowledge retrieval")
    args = parser.parse_args()
    root = args.root.resolve()
    try:
        if args.mode == "llm":
            load_dotenv(root / ".env", override=False)
            client = APIClient(LLMConfig.from_environment())
        else:
            client = MockClient()
        output = run(root, client, args.k, args.min_support, knowledge_enabled=args.knowledge,
                     output_base=root / "results" / "knowledge_comparison" / "standalone" if args.knowledge else None)
    except (OSError, ValueError, LLMError) as error:
        parser.exit(1, f"Stage 4 {args.mode} failed: {error}\n")
    print(f"Stage 4 {args.mode} recommendations saved to {output}")


if __name__ == "__main__":
    main()
