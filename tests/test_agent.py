import hashlib
import io
import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agent import ranked, recommend
from data_analyst import analyze_history
from evaluate_fitness import tie_priority
from features import ID
from hypothesis_generator import HYPOTHESIS_SCHEMA, validate_hypotheses
from llm_client import APIClient, InvalidOutput, LLMConfig, LLMError, MockClient, parse_structured
from mutation_designer import (CandidateIndex, hamming_distance, merge_and_deduplicate_candidates,
                               search_by_parent_distance, search_by_substitutions, search_by_target_positions,
                               substitution_fields)
from run_agent import DATA_FILES, MODEL_FILE, MODEL_PARAMS, PROMPT_FILES, load_allowed_inputs
from scientific_critic import validate_reviews

REFERENCE = "A" * 8
PROMPTS = {key: (ROOT / value).read_text(encoding="utf-8") for key, value in PROMPT_FILES.items()}


def variant(*tokens, fitness=None):
    sequence = list(REFERENCE)
    for token in tokens:
        sequence[int(token[1:-1])-1] = token[-1]
    sequence = "".join(sequence)
    row = {ID: hashlib.sha256(sequence.encode("ascii")).hexdigest(),
           "mutant": ":".join(tokens), "sequence": sequence, "mutation_count": str(len(tokens)),
           "mutation_positions": ";".join(token[1:-1] for token in tokens),
           "wt_amino_acids": ";".join(token[0] for token in tokens),
           "mutant_amino_acids": ";".join(token[-1] for token in tokens)}
    if fitness is not None:
        row.update(fitness=str(fitness), fitness_bin=str(int(fitness >= 2.5)))
    return row


def hypothesis(site=1, label="H1"):
    return {"hypotheses": [{
        "hypothesis_id": label, "hypothesis": "Inspect an unconfirmed site.", "strategy": "site_focused_exploration",
        "strategy_parameters": {"target_positions": [site], "min_required_matches": 1},
        "supporting_evidence": [], "exploratory": True,
        "expected_outcome": "Find candidates for measurement.", "limitations": "Effects are unknown.",
    }]}


class FlatPredictor:
    def predict(self, sequences, batch_size):
        return np.ones(len(list(sequences))) * 3


class AgentTests(unittest.TestCase):
    def setUp(self):
        self.history = [variant("A1C", fitness=3.9), variant("A2D", fitness=1.6),
                        variant("A1C", "A2E", fitness=4), variant("A1C", "A3D", fitness=3),
                        variant("A2D", "A4E", fitness=1), variant("A3D", "A4E", fitness=2)]
        self.pool = [variant("A1D"), variant("A1E"), variant("A2C"), variant("A2E"),
                     variant("A2C", "A6D"), variant("A1C", "A6D")]

    def test_history_only_and_matched_associations(self):
        report = analyze_history(self.history, min_support=2)
        self.assertEqual(report["global"]["n"], 6)
        singles = {row["substitution"]: row["experimental_fitness"]
                   for row in report["independent_single_mutations"]}
        self.assertEqual(singles, {"A1C": 3.9, "A2D": 1.6})
        record = next(r for r in report["substitution_associations"] if r["substitution"] == "A1C")
        self.assertEqual(record["n"], 3)
        self.assertEqual(record["matched_delta"], 2)
        self.assertEqual([(r["n_with"], r["n_without"], r["low_support"]) for r in record["matched_backgrounds"]],
                         [(1, 1, True), (2, 2, False)])
        self.assertEqual(record["frequency_in_high"], 1)
        self.assertEqual(record["frequency_in_low"], 0)
        self.assertEqual(report["observed_pair_cooccurrences"], [])

    def test_json_duplicate_invalid_and_schema(self):
        valid = hypothesis()
        self.assertEqual(parse_structured(json.dumps(valid), HYPOTHESIS_SCHEMA), valid)
        for bad in ("{", '{"hypotheses":[],"hypotheses":[]}', '{"hypotheses":NaN}'):
            with self.assertRaises(InvalidOutput):
                parse_structured(bad, HYPOTHESIS_SCHEMA)
        valid["hypotheses"][0]["strategy_parameters"]["min_required_matches"] = 100
        with self.assertRaises(InvalidOutput):
            parse_structured(json.dumps(valid), HYPOTHESIS_SCHEMA)

    def test_reference_substitution_and_parent_validation(self):
        for token in ("W1C", "A1X", "A0C", "A1A", "A9C"):
            with self.assertRaises(ValueError):
                substitution_fields(token, REFERENCE)
        h = hypothesis()["hypotheses"][0]
        h.update(strategy="local_parent_optimization",
                 strategy_parameters={"parent_variant_ids": ["0"*64], "max_hamming_distance": 1})
        with self.assertRaisesRegex(InvalidOutput, "measured"):
            validate_hypotheses([h], {}, {}, REFERENCE)
        h = hypothesis(site=9)["hypotheses"][0]
        with self.assertRaisesRegex(InvalidOutput, "positions"):
            validate_hypotheses([h], {}, {}, REFERENCE)
        h = hypothesis()["hypotheses"][0]
        h["exploratory"] = False
        with self.assertRaisesRegex(InvalidOutput, "exploratory"):
            validate_hypotheses([h], {}, {}, REFERENCE)

    def test_search_hamming_merge_and_exclusion(self):
        held = variant("A1C")
        index = CandidateIndex([held, *self.pool], self.history, REFERENCE)
        self.assertEqual(index.excluded_measured, 1)
        self.assertNotIn(held[ID], index.rows)
        parent, c = self.history[2], self.pool[5]
        self.assertEqual(hamming_distance(parent["sequence"], c["sequence"]), 2)
        self.assertNotIn(c[ID], search_by_parent_distance(index, [parent[ID]], 1))
        self.assertIn(c[ID], search_by_parent_distance(index, [parent[ID]], 2))
        self.assertEqual(search_by_substitutions(index, ["A1C", "A6D"], 2), {c[ID]})
        self.assertEqual(search_by_target_positions(index, [1, 6], 2, ["A1C"]), {c[ID]})
        h1 = hypothesis(site=1)["hypotheses"][0]
        h2 = hypothesis(site=6, label="H2")["hypotheses"][0]
        matches, counts = merge_and_deduplicate_candidates([h1, h2], index)
        self.assertEqual(len(matches), 4)
        self.assertEqual(matches[c[ID]], [("H1", "site_focused_exploration"), ("H2", "site_focused_exploration")])
        self.assertEqual([r["matched_count"] for r in counts], [3, 2])

    def test_ties_match_stage_three_rule(self):
        ids = [row[ID] for row in self.pool]
        prizes = [{ID: key, "predicted_fitness": 3.0} for key in ids]
        expected = [ids[i] for i in np.argsort(tie_priority(ids))]
        self.assertEqual([row[ID] for row in ranked(list(reversed(prizes)))], expected)

    def test_hidden_labels_rejected_and_critic_refs_are_row_bound(self):
        for field in ("fitness", "fitness_bin", "rank", "original_variant_id"):
            with self.assertRaisesRegex(ValueError, "unlabeled"):
                CandidateIndex([{**self.pool[0], field: 1}], self.history, REFERENCE)
        with self.assertRaisesRegex(InvalidOutput, "outside"):
            validate_reviews([{ID: self.pool[0][ID], "supporting_evidence": ["missing"]}],
                             {self.pool[0][ID]: ["sub:A1C"]}, {self.pool[0][ID]: {"A1D"}})
        with self.assertRaisesRegex(InvalidOutput, "exactly once"):
            validate_reviews([{ID: self.pool[1][ID], "supporting_evidence": []}],
                             {self.pool[0][ID]: []}, {self.pool[0][ID]: {"A1D"}})

    def test_critic_can_cite_indirect_evidence_but_cant_claim_the_exact_change(self):
        key = self.pool[0][ID]
        review = {ID: key, "supporting_evidence": ["sub:A1C"],
                  "scientific_rationale": "A1D is supported by indirect evidence at site 1.",
                  "potential_risks": "The historical substitution differs.", "limitations": "No candidate measurement."}
        allowed, mutations = {key: {"sub:A1C"}}, {key: {"A1D"}}
        validate_reviews([review], allowed, mutations)
        review["scientific_rationale"] = "This candidate contains A1C."
        with self.assertRaisesRegex(InvalidOutput, "present in the candidate"):
            validate_reviews([review], allowed, mutations)

    def run_fixture(self, fixture, k=2):
        client = MockClient(fixture)
        result = recommend(self.history, self.pool, FlatPredictor(), k, reference=REFERENCE, cutoff=2.5,
                           client=client, prompts=PROMPTS, min_support=2)
        return result, client

    def test_different_valid_mock_hypotheses_change_scored_pool(self):
        first, first_again, second = [self.run_fixture(lambda phase, payload, site=site:
                                                     hypothesis(site) if phase == "hypotheses" else
                                                     MockClient().request(phase, [], payload, 0)[0])[0]
                                      for site in (1, 1, 2)]
        self.assertEqual(first["recommendations"], first_again["recommendations"])
        self.assertEqual(first["predictions"], first_again["predictions"])
        a = {row[ID] for row in first["predictions"]}
        b = {row[ID] for row in second["predictions"]}
        self.assertEqual(len(a), 3)
        self.assertEqual(len(b), 3)
        self.assertFalse(a & b)

    def test_invalid_json_retry_then_search_shortfall_fallback(self):
        feedback = []

        def fixture(phase, payload):
            if phase == "critic":
                return MockClient().request(phase, [], payload, 0)[0]
            feedback.append(payload["previous_search_feedback"])
            return "{invalid" if len(feedback) == 1 else hypothesis(site=6)

        result, client = self.run_fixture(fixture, k=5)
        summary = result["search_summary"]
        self.assertEqual(summary["deduplicated_matches"], 2)
        self.assertEqual(summary["search_revisions"], 2)
        self.assertEqual(summary["total_scored"], 6)
        self.assertEqual(summary["fallback"]["selected"], 3)
        self.assertEqual(sum(row["selection_source"] == "fallback" for row in result["recommendations"]), 3)
        self.assertEqual(client.calls[0]["status"], "invalid_output")
        self.assertEqual(feedback[2]["deduplicated_matches"], 2)

    def test_real_mode_requires_credentials(self):
        with patch.dict("os.environ", {"LLM_API_KEY": "", "LLM_BASE_URL": "", "LLM_MODEL": ""}):
            with self.assertRaisesRegex(LLMError, "Missing real API configuration"):
                LLMConfig.from_environment()

    def test_api_request_has_no_tools_and_usage_excludes_credentials(self):
        config = LLMConfig("https://example.invalid/v1", "provider-model", "fixture-secret")
        client = APIClient(config)
        fake = io.BytesIO(json.dumps({"model": "provider-model-revision", "usage": {"total_tokens": 31},
                                      "choices": [{"message": {"content": json.dumps(hypothesis())}}]}).encode())
        with patch.object(client._opener, "open", return_value=fake) as transport:
            parsed = client.complete("hypotheses", "Return JSON.", {}, HYPOTHESIS_SCHEMA, max_tokens=100,
                                     validate=lambda value: None)
        request = transport.call_args.args[0]
        self.assertEqual(request.get_header("Authorization"), "Bearer fixture-secret")
        body = json.loads(request.data)
        self.assertEqual(body["response_format"], {"type": "json_object"})
        self.assertNotIn("tools", body)
        self.assertNotIn("fixture-secret", repr(config) + json.dumps(client.calls) + request.data.decode())
        self.assertEqual(client.calls[0]["usage"], {"total_tokens": 31})
        self.assertEqual(client.calls[0]["returned_model"], "provider-model-revision")
        self.assertEqual(parsed, hypothesis())
        self.assertNotIn("thinking", body)

    def test_official_deepseek_requests_json_without_reasoning_or_tools(self):
        config = LLMConfig("https://api.deepseek.com/v1", "fixture-model", "fixture-secret")
        client = APIClient(config)
        fake = io.BytesIO(json.dumps({
            "model": "fixture-model-revision",
            "usage": {"prompt_tokens": 20, "completion_tokens": 11, "total_tokens": 31},
            "choices": [{"message": {"content": json.dumps(hypothesis())}}],
        }).encode())
        with patch.object(client._opener, "open", return_value=fake) as mock:
            client.complete("hypotheses", "Return JSON.", {}, HYPOTHESIS_SCHEMA, max_tokens=100,
                            validate=lambda value: None)
        request = mock.call_args.args[0]
        self.assertEqual(request.full_url, "https://api.deepseek.com/v1/chat/completions")
        body = json.loads(request.data)
        self.assertEqual(body["thinking"], {"type": "disabled"})
        self.assertEqual(body["response_format"], {"type": "json_object"})
        self.assertNotIn("tools", body)
        self.assertNotIn(config.api_key, json.dumps(client.calls) + request.data.decode())
        self.assertEqual(client.calls[0]["thinking"], "disabled")
        self.assertEqual(client.calls[0]["returned_model"], "fixture-model-revision")
        self.assertEqual(client.calls[0]["usage"]["total_tokens"], 31)

    def test_loader_reads_only_permitted_paths(self):
        class Predictor:
            model_name = "ridge"
            params = MODEL_PARAMS
            encoder = type("Encoder", (), {"reference": "A"*238})()

        with TemporaryDirectory(prefix=".gfp-agent-test-", dir=ROOT) as tmp:
            root = Path(tmp)
            ref = ROOT / DATA_FILES[2]
            # Use a real reference and metadata with an empty intercepted Stage 2 table read.
            for relative in DATA_FILES[2:4]:
                dst = root / relative
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes((ROOT / relative).read_bytes())
            Predictor.encoder.reference = "".join(ref.read_text().splitlines()[1:])
            real_open = Path.open
            opened = []

            def guarded(path, *args, **kwargs):
                relative = path.relative_to(root).as_posix()
                self.assertIn(relative, DATA_FILES)
                opened.append(relative)
                return real_open(path, *args, **kwargs)

            with patch.object(Path, "open", guarded), patch("run_agent.load_split", return_value=[]) as table, \
                    patch("run_agent.FitnessPredictor.load", return_value=Predictor()) as model:
                load_allowed_inputs(root)
            self.assertEqual([call.args[1] for call in table.call_args_list], ["train_initial", "candidate_pool"])
            self.assertEqual(model.call_args.args[0], root / MODEL_FILE)
            self.assertCountEqual(opened, DATA_FILES[2:4])


if __name__ == "__main__":
    unittest.main()
