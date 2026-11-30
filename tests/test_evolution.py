import hashlib
import itertools
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agent import ranked, recommend, score_candidates
from data_processing import file_sha256
from evolution import make_protocol, oracle_subprocess, run_evolution, select_random
from evolution_files import METHODS, load_csv, load_json, round_path, save_csv, save_json
from evolution_report import report
from experiment_feedback import analyze_feedback
from features import ID, SEQUENCE_FIELDS
from fitness_model import FitnessPredictor
from knowledge_retriever import KnowledgeRetriever, validate_knowledge_hypotheses
from llm_client import InvalidOutput, MockClient
from mutation_designer import CandidateIndex, merge_and_deduplicate_candidates
from oracle import evaluate
from run_agent import MODEL_PARAMS

REFERENCE = "AAAAAA"
POOL = "data/splits/candidate_pool.csv"


def variant(*changes):
    sequence = list(REFERENCE)
    for pos, alt in changes:
        sequence[pos-1] = alt
    sequence = "".join(sequence)
    return {ID: hashlib.sha256(sequence.encode()).hexdigest(), "sequence": sequence,
            "mutant": ":".join(f"A{pos}{alt}" for pos, alt in changes), "mutation_count": str(len(changes)),
            "mutation_positions": ";".join(str(pos) for pos, _ in changes), "wt_amino_acids": ";".join("A" for _ in changes),
            "mutant_amino_acids": ";".join(alt for _, alt in changes)}


def samples():
    history = [{**variant((i, "C")), "fitness": str(i / 2)} for i in range(1, 7)]
    pool = [variant((a, alt), (b, "E")) for a, b in itertools.combinations(range(1, 7), 2) for alt in ("D", "F", "G")]
    return history, pool


class EvolutionIntegrationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(dir=ROOT, prefix=".gfp-evolution-test-")
        cls.addClassCleanup(cls.temp.cleanup)
        cls.root = Path(cls.temp.name)
        cls.output = cls.root / "result"
        for name in ("prompts", "knowledge"):
            shutil.copytree(ROOT / name, cls.root / name)
        shutil.copyfile(ROOT / "requirements.txt", cls.root / "requirements.txt")
        cls.history, cls.pool = samples()
        cls.labels = {row[ID]: str(1 + (i % 7) / 2) for i, row in enumerate(cls.pool)}
        save_csv(cls.root / POOL, SEQUENCE_FIELDS, cls.pool)
        save_csv(cls.root / "data/splits/oracle_labels.csv", (ID, "fitness"),
                 [{ID: key, "fitness": value} for key, value in cls.labels.items()])
        cls.model = FitnessPredictor("ridge", REFERENCE, MODEL_PARAMS).fit(cls.history)
        cls.captured = []

        def fixture(phase, payload):
            if phase == "critic":
                return MockClient().request(phase, [], payload, 1)[0]
            cls.captured.append(payload)
            knowledge, number = "knowledge" in payload, payload["evolution_round"]
            params = {"target_positions": [number + 1 if knowledge else 1], "min_required_matches": 1}
            item = {"hypothesis_id": "H1", "hypothesis": "Explore a test site.", "expected_outcome": "An observable result.",
                    "strategy": "site_focused_exploration", "strategy_parameters": params, "supporting_evidence": [],
                    "exploratory": True, "limitations": "Requires measurement."}
            if number > 1:
                memory = payload["recent_experimental_feedback"]
                item.update(previous_hypothesis_id=memory["previous_hypotheses"][0]["hypothesis_id"],
                            decision="revise" if knowledge else "retain", decision_reason="Considered a previous measurement.",
                            decision_evidence_ids=[memory["recent_measurements"][0]["evidence_id"]],
                            remaining_uncertainty="Unmeasured combinations remain uncertain.")
            if knowledge:
                item.update(applied_rule_ids=["K10"], knowledge_evidence_ids=["rule:K10"],
                            biological_rationale="Context is uncertain.", knowledge_based_risks="Effects depend on background.")
            return {"hypotheses": [item]}

        cls.client = MockClient(fixture)
        cls.protocol = make_protocol(cls.history, cls.root, cls.client, 42, 3, 2, "synthetic", input_paths=(POOL,))
        cls.interrupted_hash = None

        # Crash after the protected process commits its first receipt, before state advances.
        def interrupt(root, output, method, number):
            if cls.interrupted_hash is None:
                assert oracle_subprocess(root, output, method, number) == "new_receipt"
                path = round_path(output, method, number) / "oracle_results.csv"
                cls.interrupted_hash = file_sha256(path)
                raise RuntimeError("synthetic interruption after paid receipt")
            return oracle_subprocess(root, output, method, number)

        with patch("evolution.oracle_subprocess", side_effect=interrupt):
            try:
                run_evolution(cls.root, cls.output, cls.history, cls.pool, cls.model, REFERENCE, cls.client, cls.protocol)
            except RuntimeError as error:
                if str(error) != "synthetic interruption after paid receipt":
                    raise
            else:
                raise AssertionError("Expected the synthetic post-receipt interruption")
        cls.states = run_evolution(cls.root, cls.output, cls.history, cls.pool, cls.model, REFERENCE, cls.client, cls.protocol)
        cls.summary = report(cls.output, figures=False)

    def test_atomic_budget_and_idempotence(self):
        path = round_path(self.output, "random", 1) / "oracle_results.csv"
        self.assertEqual(file_sha256(path), self.interrupted_hash)
        self.assertEqual(load_json(path.parent / "round_summary.json")["receipt_status"], "existing_receipt")
        self.assertEqual(self.summary["charged_experiments"], 24)
        self.assertLess(self.summary["unique_variant_ids_across_methods"], 24)
        with patch("oracle.read_labels", side_effect=AssertionError("Cannot reread protected CSV on a paid receipt")):
            self.assertEqual(evaluate(self.root, self.output, "random", 1), "existing_receipt")
        with patch("evolution.oracle_subprocess", side_effect=AssertionError("Completed rounds should replay offline")):
            before = len(self.client.calls)
            run_evolution(self.root, self.output, self.history, self.pool, self.model, REFERENCE, self.client, self.protocol)
            self.assertEqual(len(self.client.calls), before)

    def test_per_method_counts_and_model_independence(self):
        self.assertIsNone(self.states["random"].predictor)
        self.assertEqual(len({id(state.predictor) for state in self.states.values() if state.predictor}), 3)
        for name, state in self.states.items():
            self.assertEqual(len(state.history), len(self.history) + 6)
            self.assertEqual(len(state.remaining), len(self.pool) - 6)
            attempts = load_csv(self.output / "oracle_query_log.csv")
            arms = [r[ID] for r in attempts if r["method"] == name]
            self.assertEqual(len(set(arms)), 6)
            self.assertEqual({row[ID] for row in state.history[len(self.history):]}, set(arms))
            self.assertTrue(state.remaining.isdisjoint(arms))
            if state.predictor:
                retrained = FitnessPredictor("ridge", REFERENCE, MODEL_PARAMS).fit(state.history)
                self.assertEqual(state.predictor.params, MODEL_PARAMS)
                self.assertEqual(state.predictor.predict(self.pool[0]["sequence"]), retrained.predict(self.pool[0]["sequence"]))

    def test_random_reproducibility_and_model_top_k(self):
        selected = load_csv(round_path(self.output, "random", 1) / "locked_recommendations.csv")
        self.assertEqual([r[ID] for r in selected], select_random({r[ID] for r in self.pool}, 42, 1, 2))
        self.assertTrue(all(r["predicted_fitness"] == "" for r in selected))
        index = CandidateIndex(self.pool, self.history, REFERENCE)
        expected = ranked(score_candidates(index.rows, index, {}, self.model, "model_only"))[:2]
        actual = load_csv(round_path(self.output, "model_only", 1) / "locked_recommendations.csv")
        self.assertEqual([r[ID] for r in expected], [r[ID] for r in actual])

    def test_agent_memory_scoped_to_current_arm(self):
        for payload in self.captured:
            number = payload["evolution_round"]
            if number == 1:
                self.assertNotIn("recent_experimental_feedback", payload)
                continue
            method = "knowledge_agent" if "knowledge" in payload else "llm_agent"
            known = load_csv(round_path(self.output, method, number-1) / "oracle_results.csv")
            rows = payload["recent_experimental_feedback"]["recent_measurements"]
            self.assertEqual([(r[ID], r["experimental_fitness"]) for r in rows],
                             [(r[ID], float(r["fitness"])) for r in known])
        knowledge = load_json(round_path(self.output, "knowledge_agent", 3) / "knowledge_graph_summary.json")
        self.assertEqual(knowledge["after"]["history_size"], len(self.history) + 6)
        self.assertFalse((round_path(self.output, "llm_agent", 3) / "knowledge_graph_summary.json").exists())
        traces = load_json(self.output / "agent_strategy_evolution.json")
        self.assertEqual(traces["knowledge_agent"][1]["hypotheses"][0]["decision"], "revise")

    def test_receipts_only_contain_selected_real_values(self):
        ledger = load_csv(self.output / "oracle_query_log.csv")
        for record in ledger:
            directory = round_path(self.output, record["method"], int(record["round"]))
            lock = load_json(directory / "recommendation_manifest.json")
            self.assertIn(record[ID], lock["variant_ids"])
            self.assertEqual(self.labels[record[ID]], record["fitness"])


class OracleRejectTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(dir=ROOT, prefix=".gfp-evolution-test-")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.output = self.root / "run"
        self.pool = samples()[1]
        save_csv(self.root / POOL, SEQUENCE_FIELDS, self.pool)
        save_json(self.output / "experiment_protocol.json", {"method_order": METHODS, "rounds": 2, "budget_per_round": 1,
                                                              "input_files_sha256": {POOL: file_sha256(self.root / POOL)}})

    def write_lock(self, method, number, keys):
        from evolution_files import LOCK_FIELDS

        directory = round_path(self.output, method, number)
        table = directory / "locked_recommendations.csv"
        trace = directory / "selection_trace.json"
        save_csv(table, LOCK_FIELDS, [{"rank": rank, ID: key} for rank, key in enumerate(keys, 1)])
        save_json(trace, {})
        save_json(directory / "recommendation_manifest.json",
                  {"method": method, "round": number, "count": 1, "variant_ids": keys,
                   "protocol_sha256": file_sha256(self.output / "experiment_protocol.json"),
                   "recommendation_sha256": file_sha256(table), "selection_sha256": file_sha256(trace)})

    def test_no_read_before_all_arms_lock(self):
        self.write_lock("random", 1, [self.pool[0][ID]])
        with patch("oracle.read_labels", side_effect=AssertionError("Oracle opened before barrier")):
            with self.assertRaises(FileNotFoundError):
                evaluate(self.root, self.output, "random", 1)

    def test_budget_and_non_candidate_rejected_before_protected_read(self):
        with patch("oracle.read_labels", side_effect=AssertionError("Invalid request disclosed labels")):
            for method in METHODS:
                self.write_lock(method, 1, [self.pool[0][ID]])
            self.write_lock("random", 1, [row[ID] for row in self.pool[:2]])
            with self.assertRaisesRegex(ValueError, "count"):
                evaluate(self.root, self.output, "random", 1)
            self.write_lock("random", 1, ["never-in-pool"])
            with self.assertRaisesRegex(ValueError, "outside the candidate pool"):
                evaluate(self.root, self.output, "random", 1)

    def test_disallow_repeat_within_arm_and_allow_between_arms(self):
        key = self.pool[0][ID]
        save_csv(self.root / "data/splits/oracle_labels.csv", (ID, "fitness"),
                 [{ID: row[ID], "fitness": "1"} for row in self.pool])
        for method in METHODS:
            for number in (1, 2):
                self.write_lock(method, number, [key])
        self.assertEqual(evaluate(self.root, self.output, "random", 1), "new_receipt")
        self.assertEqual(evaluate(self.root, self.output, "llm_agent", 1), "new_receipt")
        with patch("oracle.read_labels", side_effect=AssertionError("Duplicate request read the hidden file")):
            with self.assertRaisesRegex(ValueError, "already measured"):
                evaluate(self.root, self.output, "random", 2)


class StabilityTest(unittest.TestCase):
    def test_generation_and_review_failure_keep_locked_fallback(self):
        history, pool = samples()
        model = FitnessPredictor("ridge", REFERENCE, MODEL_PARAMS).fit(history)
        chosen = []
        trace = {}
        result = recommend(history, pool, model, k=2, reference=REFERENCE, cutoff=2.5, round_id=1, trace=trace,
                           client=MockClient(lambda phase, payload: "invalid response"), prompts={"hypotheses": "", "critic": ""},
                           on_selection=lambda rows, _: chosen.extend(r[ID] for r in rows))
        self.assertEqual(chosen, [r[ID] for r in result["recommendations"]])
        self.assertEqual(trace["hypothesis_generation_status"], "failed_fallback")
        self.assertEqual(trace["critic_status"], "critic_failed")
        self.assertTrue(all(r["selection_source"] == "fallback" for r in result["recommendations"]))

    def test_critic_receives_two_batches_of_at_most_ten(self):
        history, pool = samples()
        model = FitnessPredictor("ridge", REFERENCE, MODEL_PARAMS).fit(history)
        sizes = []

        def fixture(phase, payload):
            if phase == "critic":
                sizes.append(len(payload["recommendations"]))
            return MockClient().request(phase, [], payload, 1)[0]

        recommend(history, pool, model, k=20, reference=REFERENCE, cutoff=2.5, round_id=1,
                  client=MockClient(fixture), prompts={"hypotheses": "", "critic": ""})
        self.assertEqual(sizes, [10, 10])

    def test_site_requires_any_of_preferred_substitutions(self):
        pool = [variant((1, "C"), (2, "E")), variant((1, "D"), (2, "E")), variant((1, "D"), (2, "F"))]
        index = CandidateIndex(pool, [], REFERENCE)
        hypothesis = {"hypothesis_id": "H1", "strategy": "site_focused_exploration", "strategy_parameters":
                      {"target_positions": [1, 2], "min_required_matches": 2, "preferred_substitutions": ["A1C", "A2F"]}}
        matches, counts = merge_and_deduplicate_candidates([hypothesis], index)
        self.assertEqual(set(matches), {pool[0][ID], pool[2][ID]})
        self.assertIn("at least one exact", counts[0]["executable_search"])

    def test_k01_requires_a_cited_high_independent_single(self):
        from data_analyst import analyze_history, prompt_summary

        history, _ = samples()
        knowledge = KnowledgeRetriever(ROOT, REFERENCE)
        analysis = analyze_history(history)
        knowledge.bind_history(history, analysis)
        packet = knowledge.for_hypotheses(prompt_summary(analysis))
        item = {"strategy": "combine_substitutions", "strategy_parameters": {"preferred_substitutions": ["A1C"]},
                "applied_rule_ids": ["K01"], "knowledge_evidence_ids": ["rule:K01"], "supporting_evidence": ["single:A1C"]}
        with self.assertRaisesRegex(InvalidOutput, "high-fitness threshold"):
            validate_knowledge_hypotheses([item], packet, {})
        item["strategy_parameters"]["preferred_substitutions"] = ["A6C"]
        item["supporting_evidence"] = ["single:A6C"]
        validate_knowledge_hypotheses([item], packet, {})

    def test_feedback_keeps_overlap_and_unavailable_outcomes(self):
        hypotheses = [{"hypothesis_id": k, "strategy_parameters": {}} for k in ("H1", "H2", "H3")]
        row = {"experimental_fitness": 4.0, "rank": 1, "predicted_fitness": 3.2, "residual": -.8,
               "mutation_count": 1, "mutant": "A1C", "hypothesis_ids": ["H1", "H2"], "selection_source": "hypothesis"}
        other = {**row, "rank": 2, "experimental_fitness": 1.4, "predicted_fitness": 3.2, "residual": 1.8,
                 "hypothesis_ids": [], "selection_source": "fallback"}
        feedback = analyze_feedback([row, other], hypotheses,
                                    {"attempts": [{"candidate_counts_by_hypothesis": [{"hypothesis_id": h["hypothesis_id"],
                                                                                    "matched_count": 1} for h in hypotheses]}]},
                                    3.5, {"high": 2.5, "elite": 3.5, "initial_best": 3.5})
        self.assertEqual([r["n"] for r in feedback["hypotheses"]], [1, 1, 0])
        self.assertEqual(feedback["hypotheses"][2]["status"], "unavailable")
        self.assertIsNone(feedback["hypotheses"][2]["mean"])
        self.assertEqual(feedback["cases"]["underestimated"], [row])
        self.assertEqual(feedback["cases"]["overestimated"], [other])
        self.assertEqual(feedback["source_performance"]["fallback"]["mean"], 1.4)


if __name__ == "__main__":
    unittest.main()
