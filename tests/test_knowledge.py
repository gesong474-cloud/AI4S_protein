import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agent import recommend
from data_analyst import analyze_history, prompt_summary
from features import ID
from hypothesis_generator import HYPOTHESIS_SCHEMA, KNOWLEDGE_HYPOTHESIS_SCHEMA
from knowledge_graph import build_graph, query
from knowledge_retriever import KnowledgeRetriever, validate_knowledge_hypotheses, validate_knowledge_reviews
from llm_client import InvalidOutput, MockClient, parse_structured
from mutation_annotation import KNOWLEDGE_FILES, MutationAnnotator
from mutation_designer import CandidateIndex, merge_and_deduplicate_candidates
from test_agent import PROMPTS, REFERENCE, FlatPredictor, hypothesis, variant


class Stage5Tests(unittest.TestCase):
    def setUp(self):
        self.history = [variant("A1C", fitness=3.9), variant("A2D", fitness=1.6),
                        variant("A1C", "A2E", fitness=4), variant("A1C", "A3D", fitness=3),
                        variant("A2D", "A4E", fitness=1), variant("A3D", "A4E", fitness=2)]
        self.pool = [variant("A1D"), variant("A1E"), variant("A2C"), variant("A2E"),
                     variant("A2C", "A6D"), variant("A1C", "A6D")]
        self.analysis = analyze_history(self.history, min_support=2)

    def test_twenty_residues_and_source_scales(self):
        model = MutationAnnotator(ROOT, "KIC")
        self.assertEqual(len(model.residues), 20)
        self.assertCountEqual(model.residues, "ACDEFGHIKLMNPQRSTVWY")
        for residue in model.residues.values():
            for field in ("hydropathy", "numerical_polarity", "molecular_volume"):
                self.assertTrue(np.isfinite(residue[field]))
                self.assertIn(model.sources["scales"][field]["source"], model.sources)
            self.assertTrue(residue["notes"])
        self.assertEqual(model.residues["G"]["molecular_volume"], 3)
        self.assertEqual(model.residues["I"]["hydropathy"], 4.5)
        self.assertEqual(model.residues["H"]["charge"], "neutral_or_positive")

    def test_blosum_charge_reversal_deltas_and_aggregation(self):
        model = MutationAnnotator(ROOT, "KIC")
        first = model.substitution("K1E")
        self.assertEqual(first["blosum62"], 1)
        self.assertTrue(first["charge_reversal"])
        self.assertAlmostEqual(first["delta_hydropathy"], .4)
        self.assertEqual(first["delta_volume"], -36)
        second = model.substitution("I2V")
        self.assertEqual(second["blosum62"], 3)
        _, packet = model.variant("K1E:I2V:C3G")
        self.assertEqual(packet["mutation_count"], 3)
        self.assertEqual(packet["charge_reversals"], 1)
        self.assertEqual(packet["special_residue_substitutions"], 1)
        self.assertAlmostEqual(packet["mean_blosum62"],
                               np.mean([first["blosum62"], second["blosum62"], model.substitution("C3G")["blosum62"]]))
        self.assertAlmostEqual(sum(packet[f"fraction_{key}_blosum62"] for key in ("positive", "zero", "negative")), 1)

    def test_reference_validation(self):
        model = MutationAnnotator(ROOT, "KIC")
        for token in ("K1*", "A1V", "K0E", "K4E", "K1K", "K1X"):
            with self.assertRaises(ValueError):
                model.substitution(token)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            model.variant("K1E:K1A")

    def test_observation_graph_and_history_updates(self):
        retriever = KnowledgeRetriever(ROOT, REFERENCE)
        retriever.bind_history(self.history, self.analysis)
        graph = retriever.graph
        self.assertIn(("mutation:A1C", "substitutes_to", "aa:C"), query(graph, substitution="A1C"))
        self.assertIn(("mutation:A1C", "occurs_at", "position:1"), query(graph, position=1))
        self.assertEqual(graph.nodes[f"observation:{self.history[0][ID]}"]["evidence_type"], "independent_single")
        self.assertNotIn(f"variant:{self.pool[0][ID]}", graph)
        self.assertTrue(any(edge[1] == "has_measured_fitness"
                            for edge in query(graph, observed_variant_id=self.history[0][ID])))
        self.assertNotIn("improves_fitness", {v["relation"] for _, _, v in graph.edges(data=True)})
        published_outcome = {**self.pool[0], "fitness": "2.7", "fitness_bin": "1"}
        updated = [*self.history, published_outcome]
        retriever.bind_history(updated, analyze_history(updated, min_support=2))
        self.assertEqual(retriever.graph.nodes[f"observation:{published_outcome[ID]}"]["fitness"], 2.7)

    def test_retriever_files_and_relevant_mutations_only(self):
        accessed = []
        original = Path.read_text

        def audited(path, *args, **kwargs):
            accessed.append(path.relative_to(ROOT).as_posix())
            self.assertIn(accessed[-1], KNOWLEDGE_FILES)
            return original(path, *args, **kwargs)

        with patch.object(Path, "read_text", audited):
            engine = KnowledgeRetriever(ROOT, REFERENCE)
            engine.bind_history(self.history, self.analysis)
            packet = engine.for_hypotheses(prompt_summary(self.analysis))
        self.assertCountEqual(accessed, KNOWLEDGE_FILES)
        self.assertIn("mutation_annotation:A1C", packet["mutations"])
        self.assertNotIn("mutation_annotation:A6D", packet["mutations"])
        self.assertEqual(set(packet["rules"]), {f"rule:K{i:02d}" for i in range(1, 11)})

    def test_rule_and_citation_scope(self):
        engine = KnowledgeRetriever(ROOT, REFERENCE)
        engine.bind_history(self.history, self.analysis)
        packet = engine.for_hypotheses(prompt_summary(self.analysis))
        decision = hypothesis(site=1)["hypotheses"][0] | {
            "knowledge_evidence_ids": ["mutation_annotation:A1C"], "applied_rule_ids": ["K02"]}
        validate_knowledge_hypotheses([decision], packet, {})
        for replacement in ({"knowledge_evidence_ids": ["mutation_annotation:A6D"]},
                            {"applied_rule_ids": ["K06"]}, {"applied_rule_ids": ["K99"]}):
            with self.assertRaises(InvalidOutput):
                validate_knowledge_hypotheses([decision | replacement], packet, {})
        with self.assertRaises(InvalidOutput):
            validate_knowledge_reviews([{ID: "example", "applied_rule_ids": ["K04"],
                                         "knowledge_evidence_ids": ["mutation_annotation:A7D"]}],
                                       {"allowed_by_candidate": {"example": ["rule:K04"]}})

    def test_shared_optional_mutation_limit(self):
        h = hypothesis(site=1)["hypotheses"][0]
        h["strategy_parameters"]["max_total_mutations"] = 1
        h["mutation_limit_reason"] = "Focus on simple backgrounds."
        parse_structured(json.dumps({"hypotheses": [h]}), HYPOTHESIS_SCHEMA)
        advanced = h | {"knowledge_evidence_ids": ["rule:K05"], "applied_rule_ids": ["K05"],
                        "biological_rationale": "A small background is easier to interpret.",
                        "knowledge_based_risks": "The count is a design choice."}
        parse_structured(json.dumps({"hypotheses": [advanced]}), KNOWLEDGE_HYPOTHESIS_SCHEMA)
        index = CandidateIndex(self.pool, self.history, REFERENCE)
        matched, _ = merge_and_deduplicate_candidates([h], index)
        self.assertEqual(set(matched), {self.pool[0][ID], self.pool[1][ID]})
        self.assertEqual(len(index.rows), 6)

    def test_mock_modes_use_shared_search_with_different_input(self):
        def fixture(phase, payload):
            self.assertEqual("knowledge" in payload, enhanced)
            if phase == "hypotheses":
                h = hypothesis(site=2 if enhanced else 1)["hypotheses"][0]
                if enhanced:
                    h.update(knowledge_evidence_ids=["rule:K10"], applied_rule_ids=["K10"],
                             biological_rationale="Aim for a future experimental comparison at this site.",
                             knowledge_based_risks="The candidate score is still untested.")
                return {"hypotheses": [h]}
            return json.loads(MockClient().request(phase, [], payload, 0)[0])

        results, traces = [], []
        for enhanced in (False, True, True):
            trace = {}
            knowledge = KnowledgeRetriever(ROOT, REFERENCE) if enhanced else None
            result = recommend(self.history, self.pool, FlatPredictor(), k=2, reference=REFERENCE,
                               cutoff=2.5, client=MockClient(fixture), prompts=PROMPTS, min_support=2,
                               trace=trace, knowledge=knowledge)
            self.assertEqual(result["search_summary"]["total_scored"], 3)
            self.assertTrue(all("fitness" not in row and "experimental_fitness" not in row
                                for row in result["predictions"]))
            results.append(result)
            traces.append(trace)
        self.assertEqual(results[1]["recommendations"], results[2]["recommendations"])
        self.assertEqual(traces[0]["llm_input_data_summary"], traces[1]["llm_input_data_summary"])
        self.assertEqual(traces[0]["selection_rule"], traces[1]["selection_rule"])
        self.assertNotIn("knowledge_hypothesis_packet", traces[0])
        self.assertNotEqual({r[ID] for r in results[0]["predictions"]},
                            {r[ID] for r in results[1]["predictions"]})

    def test_critic_recovery_preserves_search_and_never_resamples(self):
        engine = KnowledgeRetriever(ROOT, REFERENCE)

        def fixture(phase, payload):
            if phase == "hypotheses":
                h = hypothesis(site=1)["hypotheses"][0]
                h.update(knowledge_evidence_ids=["rule:K10"], applied_rule_ids=["K10"],
                         biological_rationale="Prioritize future tests.", knowledge_based_risks="Unmeasured fitness.")
                return {"hypotheses": [h]}
            return json.loads(MockClient().request(phase, [], payload, 0)[0])

        options = dict(reference=REFERENCE, cutoff=2.5, prompts=PROMPTS, min_support=2, knowledge=engine)
        original = recommend(self.history, self.pool, FlatPredictor(), 2, client=MockClient(fixture), **options)

        def require_critic(phase, payload):
            self.assertEqual(phase, "critic")
            return fixture(phase, payload)

        trace = {}
        replay = recommend(self.history, self.pool, FlatPredictor(), 2, client=MockClient(require_critic),
                           resume_search=original["search_summary"], trace=trace, **options)
        self.assertEqual(original["recommendations"], replay["recommendations"])
        self.assertEqual(original["predictions"], replay["predictions"])
        self.assertEqual(len(trace["critic_recovery_batches"]), 1)
