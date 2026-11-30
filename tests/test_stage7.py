import hashlib
import json
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from analyze_results import keyed, matches_lf_snapshot, recommendations, representative_sequences, snapshot, verify_batch
from evolution_files import METHODS, load_csv
from experiment_feedback import variant_feedback
from features import ID
from mutation_annotation import MutationAnnotator
from stage7_metrics import adjusted_background, complexity, count_mutations, mutation_tokens, property_tables, site_tables, summarize
from stage7_presentation import attributed

REF = "ACDEF"
THRESHOLDS = {"high": 2.5, "elite": 3.75, "initial_best": 4.0}


def variant(mutant):
    tokens, positions = mutation_tokens(mutant, REF)
    sequence = list(REF)
    for token, position in zip(tokens, positions, strict=True):
        sequence[position-1] = token[-1]
    sequence = "".join(sequence)
    return {ID: hashlib.sha256(sequence.encode()).hexdigest(), "sequence": sequence, "mutant": mutant,
            "mutation_count": str(len(positions)), "mutation_positions": ";".join(map(str, positions)),
            "wt_amino_acids": ";".join(t[0] for t in tokens), "mutant_amino_acids": ";".join(t[-1] for t in tokens)}


class Stage7Tests(unittest.TestCase):
    def scratch(self):
        context = tempfile.TemporaryDirectory(dir=ROOT, prefix=".gfp-evolution-test-")
        self.addCleanup(context.cleanup)
        return Path(context.name)

    def test_receipt_ranking_and_serialized_experimental_values(self):
        rows = [variant("A1K"), variant("C2W")]
        scores = [2.6, 3.9]
        locks = [{**row, "rank": str(i), "predicted_fitness": str(4.1-.1*i), "selection_source": "model_only",
                  "hypothesis_ids": "[]", "strategies": "[]"} for i, row in enumerate(rows, 1)]
        receipts = [{"method": "model_only", "round": "1", ID: row[ID], "fitness": str(score)}
                    for row, score in zip(rows, scores, strict=True)]
        feedback = variant_feedback(locks, receipts, "model_only", 1, THRESHOLDS["high"])
        serial = [{k: json.dumps(v) if isinstance(v, list) else str(v) for k, v in row.items()} for row in feedback]
        pool = {row[ID]: row for row in rows}
        actual = verify_batch("model_only", 1, locks, receipts, keyed(serial), keyed(receipts), pool, REF, THRESHOLDS, {})
        self.assertEqual([r[ID] for r in actual], [r[ID] for r in locks])
        self.assertEqual([r["elite_hit"] for r in actual], [False, True])
        serial[0]["experimental_fitness"] = "3.999"
        with self.assertRaisesRegex(ValueError, "experiment record differs"):
            verify_batch("model_only", 1, locks, receipts, keyed(serial), keyed(receipts), pool, REF, THRESHOLDS, {})
        with self.assertRaisesRegex(ValueError, "locked order"):
            verify_batch("model_only", 1, locks, receipts[::-1], keyed(serial), keyed(receipts), pool, REF, THRESHOLDS, {})

    def test_topk_export_preserves_shared_ids_and_draw_order(self):
        directory = self.scratch()
        sample = [{**variant(m), "rank": rank, "method": method, "round": number,
                   "predicted_fitness": None if method == "random" else 3.7,
                   "experimental_fitness": float(rank)} for method in METHODS for number in range(1, 4)
                  for rank, m in enumerate(("A1K", "C2W"), start=1)]
        recommendations(sample, directory)
        filename = directory / "top20" / "random_round_1.csv"
        before = snapshot(directory)
        self.assertEqual([r["mutant"] for r in load_csv(filename)], ["A1K", "C2W"])
        self.assertEqual([r["predicted_fitness"] for r in load_csv(filename)], ["", ""])
        self.assertEqual(len(load_csv(directory / "top20_recommendations_all_methods.csv")), 24)
        recommendations(sample, directory)
        self.assertEqual(snapshot(directory), before)

    def test_site_frequency_and_exact_count_adjustment(self):
        rows = [variant(token) for token in ("A1K", "C2W", "A1L:C2Y", "A1M:C2Y", "C2W:D3E")]
        sites, subs, strata, counts = count_mutations(rows, REF)
        self.assertEqual((sites[1], subs["C2W"], counts[1]), (3, 2, 2))
        self.assertAlmostEqual(sites[1]/len(rows), .6)
        self.assertAlmostEqual(adjusted_background(1, strata, counts, Counter({1: 1, 2: 3})), .625)
        self.assertEqual(adjusted_background(5, strata, counts, Counter({2: 1})), 0)
        self.assertIsNone(adjusted_background(5, strata, counts, Counter()))
        with self.assertRaisesRegex(ValueError, "missing"):
            adjusted_background(1, strata, counts, Counter({3: 1}))
        self.assertEqual(mutation_tokens("A1L:C2Y", REF), (("A1L", "C2Y"), (1, 2)))
        with self.assertRaises(ValueError):
            mutation_tokens("A1L:A1M", REF)

    def test_complexity_and_elite_empty_stats(self):
        self.assertEqual([complexity(n) for n in (1, 2, 3, 15)], ["Single", "Double", "Multiple", "Multiple"])
        self.assertIsNone(summarize([], THRESHOLDS)["elite_rate"])
        self.assertIsNone(summarize([], THRESHOLDS)["mean"])
        sample = [{"experimental_fitness": v, "residual": None} for v in (2.5, 3.75, 4.0, 4.00000001)]
        result = summarize(sample, THRESHOLDS)
        self.assertEqual((result["high_count"], result["elite_count"], result["exceeding_initial_best"]), (4, 3, 1))

    def test_raw_enrichment_and_low_background_support(self):
        pool = [variant("A1K"), variant("C2W")]
        initial = [{**variant("D3E"), "fitness": "3.7"}]
        observed = [{**pool[0], "method": method, "round": 1, "mutation_count": 1,
                     "experimental_fitness": 3.7, "elite_hit": False, "residual": None} for method in METHODS]
        tables, _, _ = site_tables(observed, initial, pool, REF, THRESHOLDS, [])
        raw = {row["position"]: row for row in tables["position_enrichment"] if row["method"] == "random"}
        self.assertEqual(raw[1]["enrichment"], 2)
        self.assertTrue(raw[1]["low_background_support"])
        self.assertIsNone(raw[5]["enrichment"])
        self.assertFalse(any(row["among_supported_adjusted_enrichment"] for row in tables["prioritized_site_evidence"]))

    def test_property_aggregation_weighting(self):
        rows = [{**variant(mutant), "method": "llm_agent", "round": 1, "experimental_fitness": 3.7,
                 "elite_hit": False} for mutant in ("A1K", "D3E:E4D")]
        annotator = MutationAnnotator(ROOT, REF)
        variants = property_tables(rows, annotator)
        events = variants["mutation_property_annotations"]
        method = [row for row in variants["method_property_comparison"] if row["method"] == "llm_agent"]
        self.assertEqual(len(events), 3)
        self.assertEqual(method[0]["charge_gain_fraction"], .5)
        self.assertAlmostEqual(method[1]["charge_gain_fraction"], 1/3)
        self.assertEqual(method[0]["mean_mutation_count"], 1.5)
        self.assertAlmostEqual(method[1]["mean_mutation_count"], 5/3)

    def test_representative_reference_position_validation_and_checksums(self):
        directory = self.scratch()
        initial = [{**variant("A1K"), "fitness": "4.0"}]
        refs = [{**variant(mutant), "method": "llm_agent", "round": 1, "predicted_fitness": 3.7,
                 "experimental_fitness": 3.9, "selection_source": "hypothesis", "hypothesis_ids": ["R1:H1"]}
                for mutant in ("C2W", "D3E", "E4D", "F5G")]
        with patch("analyze_results.CASES", tuple(r["mutant"] for r in refs)):
            representative_sequences(refs, initial, REF, {"initial_best_variant": {ID: initial[0][ID]}}, directory)
        first = load_csv(directory / "representative_variants.csv")[0]
        self.assertEqual(first["sequence"], REF)
        self.assertEqual(first["experimental_fitness"], "")
        self.assertEqual(len((directory / "representative_sequences.fasta").read_text().splitlines()), 12)
        alignment = (directory / "representative_sequence_alignment.txt").read_text(encoding="utf-8").splitlines()
        self.assertEqual(sum(line.count("^") for line in alignment), 5)
        self.assertTrue(all(line == line.rstrip() for line in alignment))
        file = directory / "archive.txt"
        file.write_bytes(b"sample\r\n")
        before = snapshot(directory)
        self.assertTrue(matches_lf_snapshot(file, hashlib.sha256(b"sample\n").hexdigest()))
        self.assertEqual(before, snapshot(directory))

    def test_overlapping_hypothesis_attribution(self):
        row = {"hypothesis_ids": ["R1:H1", "R1:H2"]}
        self.assertEqual(attributed([row], "R1:H1"), [row])
        self.assertEqual(attributed([row], "R1:H2"), [row])
        self.assertEqual(attributed([row], "R2:H1"), [])


if __name__ == "__main__":
    unittest.main()
