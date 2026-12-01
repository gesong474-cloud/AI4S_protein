import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from shutil import copyfile
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from evolution_files import METHODS, load_csv, load_json
from features import ID, SEQUENCE_FIELDS
from mutation_annotation import KNOWLEDGE_FILES
from run_demo import KNOWLEDGE_PROMPTS, PROMPT_FILES, gfp_data, run_demo, synthetic_data


class DemoTests(unittest.TestCase):
    def test_synthetic_inputs_deterministic_disjoint_and_unlabeled(self):
        reference, history, pool, labels, source = synthetic_data(42)
        self.assertEqual(synthetic_data(42), (reference, history, pool, labels, source))
        self.assertEqual((len(history), len(pool)), (48, 127))
        self.assertTrue({r[ID] for r in history}.isdisjoint(r[ID] for r in pool))
        self.assertEqual({r[ID] for r in pool}, {r[ID] for r in labels})
        self.assertTrue(all(tuple(row) == SEQUENCE_FIELDS for row in pool))
        self.assertTrue(all({ID, "fitness"} == set(row) for row in labels))
        self.assertEqual(source["source"], "synthetic")

    def test_protected_output_and_existing_directories(self):
        with self.assertRaisesRegex(ValueError, "results/demo"):
            run_demo(ROOT, ROOT / "results/evolution/stage6-deepseek-seed42")
        with tempfile.TemporaryDirectory(dir=ROOT, prefix=".gfp-evolution-test-") as temporary:
            root = Path(temporary)
            output = root / "results/demo/existing"
            output.mkdir(parents=True)
            sentinel = output / "untouched"
            sentinel.write_bytes(b"test")
            with self.assertRaises(FileExistsError):
                run_demo(root, output)
            self.assertEqual(sentinel.read_bytes(), b"test")

    def test_demo_runs_four_methods_and_budget_without_real_api(self):
        with tempfile.TemporaryDirectory(dir=ROOT, prefix=".gfp-evolution-test-") as temporary:
            root = Path(temporary)
            for relative in (*PROMPT_FILES.values(), *KNOWLEDGE_PROMPTS.values(), *KNOWLEDGE_FILES,
                             "requirements.txt"):
                target = root / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                copyfile(ROOT / relative, target)
            output = root / "results/demo/fixture"
            with patch("llm_client.APIClient.request", side_effect=AssertionError("Unexpected real LLM")):
                metadata = run_demo(root, output, budget=2)
            self.assertEqual(metadata["charged_experiments"], 24)
            self.assertEqual(metadata["mode"], "mock")
            self.assertEqual(metadata["external_api_calls"], 0)
            run = output / "experiment"
            observations = load_csv(run / "all_experimental_results.csv")
            self.assertEqual(Counter((r["method"], r["round"]) for r in observations),
                             {(method, str(i)): 2 for method in METHODS for i in range(1, 4)})
            self.assertEqual(len({(r["method"], r[ID]) for r in observations}), 24)
            self.assertEqual(load_json(run / "experiment_protocol.json")["demo_dataset"]["source"], "synthetic")
            self.assertTrue((run / "figure_1_cumulative_best.png").is_file())
            for method in METHODS[2:]:
                trace = load_json(run / method / "round_3/agent_trace.json")
                self.assertTrue(trace["llm_calls"])
                self.assertTrue(all(call["mode"] == "mock" for call in trace["llm_calls"]))

    def test_gfp_only_samples_disclosed_training_and_candidate_scores(self):
        with patch("oracle.read_labels", side_effect=AssertionError("Unexpected access to the formal label store")):
            reference, history, pool, labels, source = gfp_data(ROOT, 42)
        self.assertEqual((len(reference), len(history), len(pool)), (238, 72, 72))
        expected = {r[ID]: float(r["experimental_fitness"]) for r in load_csv(
            ROOT / "results/evolution/stage6-deepseek-seed42/all_experimental_results.csv")}
        self.assertEqual({r[ID]: float(r["fitness"]) for r in labels}, {r[ID]: expected[r[ID]] for r in pool})
        self.assertEqual(source["source"], "gfp-disclosed-subset")


if __name__ == "__main__":
    unittest.main()
