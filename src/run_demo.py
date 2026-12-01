"""Run the three-round four-method benchmark on a small, isolated Mock dataset."""

import argparse
import hashlib
import json
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
from shutil import copyfile

import numpy as np

from data_processing import AMINO_ACIDS, file_sha256
from evolution import MODEL_PARAMS, make_protocol, run_evolution, source_digest
from evolution_files import load_csv, save_csv, save_json
from evolution_report import report
from features import ID, LABELED_FIELDS, SEQUENCE_FIELDS, check_disjoint, load_reference, load_split
from fitness_model import FitnessPredictor
from llm_client import MockClient
from mutation_annotation import KNOWLEDGE_FILES
from mutation_designer import validate_variant
from run_agent import KNOWLEDGE_PROMPTS, PROMPT_FILES

REPO = Path(__file__).resolve().parents[1]
DEMO_BASE = Path("results/demo")
FORMAL = Path("results/evolution/stage6-deepseek-seed42")
TRAIN = Path("data/splits/train_initial.csv")
POOL = Path("data/splits/candidate_pool.csv")
LABELS = Path("data/splits/oracle_labels.csv")
REFERENCE = Path("data/processed/demo_reference.fasta")
ROUNDS = 3
SEED = 42


def synthetic_variant(reference, substitutions):
    sequence = list(reference)
    for pos, aa in substitutions:
        sequence[pos - 1] = aa
    sequence = "".join(sequence)
    positions = [pos for pos, _ in substitutions]
    wild = [reference[pos - 1] for pos in positions]
    alt = [aa for _, aa in substitutions]
    return dict(zip(SEQUENCE_FIELDS, (hashlib.sha256(sequence.encode("ascii")).hexdigest(),
                                      ":".join(f"{w}{pos}{a}" for w, pos, a in zip(wild, positions, alt, strict=True)),
                                      sequence, str(len(positions)), ";".join(map(str, positions)),
                                      ";".join(wild), ";".join(alt)), strict=True))


def synthetic_data(seed):
    reference = AMINO_ACIDS
    rng = np.random.default_rng(seed)
    effects = (-.6, .3, -.2, .7, -.45, .15, .4, -.3, .6, -.15)
    alternatives = [(i + 1, AMINO_ACIDS[(i + 7) % len(AMINO_ACIDS)]) for i in range(len(effects))]
    history, pool, labels = [], [], []
    for count, training_count in enumerate((8, 16, 24), 1):
        options = list(combinations(alternatives, count))
        training_indices = set(rng.choice(len(options), size=training_count, replace=False))
        for index, substitutions in enumerate(options):
            row = synthetic_variant(reference, substitutions)
            positions = {pos for pos, _ in substitutions}
            score = round(2.6 + sum(effects[pos - 1] for pos in positions)
                          + .55 * {2, 4}.issubset(positions) - .65 * {7, 9}.issubset(positions)
                          + float(rng.normal(0, .08)), 8)
            if index in training_indices:
                history.append({**row, "fitness": str(score), "fitness_bin": str(int(score >= 2.5))})
            else:
                pool.append(row)
                labels.append({ID: row[ID], "fitness": str(score)})
    return reference, history, pool, labels, {
        "source": "synthetic", "label_origin": "seeded artificial effects, two interaction terms and Gaussian noise",
        "fitness_unit": "synthetic score; not an experimental measurement",
        "source_files_sha256": {},
    }


def choose(rows, n, rng):
    ordered = sorted(rows, key=lambda row: row[ID])
    return [ordered[i] for i in sorted(rng.choice(len(ordered), size=n, replace=False))]


def gfp_data(root, seed):
    encoder, _ = load_reference(root)
    full_history = load_split(root, "train_initial", encoder)
    revealed_path = root / FORMAL / "all_experimental_results.csv"
    log_path = root / FORMAL / "oracle_query_log.csv"
    revealed = load_csv(revealed_path)
    ledger_rows = load_csv(log_path)
    ledger = {(row["method"], row["round"], row[ID]): float(row["fitness"]) for row in ledger_rows}
    if len(ledger) != 240 or len(revealed) != 240 or len(ledger_rows) != 240:
        raise ValueError("The GFP demo requires the completed 240-observation archive")
    seen = {}
    for row in revealed:
        key = row["method"], row["round"], row[ID]
        score = row["experimental_fitness"]
        if ledger.pop(key, None) != float(score):
            raise ValueError(f"Saved fitness differs from its disclosed receipt for {key}")
        if row[ID] in seen and float(seen[row[ID]]) != float(score):
            raise ValueError(f"Different disclosed scores for {row[ID]}")
        seen[row[ID]] = score
    candidates = load_split(root, "candidate_pool", encoder)
    available = [row for row in candidates if row[ID] in seen]
    if ledger or len(available) != len(seen):
        raise ValueError("The revealed archive does not map to the allowed GFP candidate sequences")
    rng = np.random.default_rng(seed)
    history = choose(full_history, 72, rng)
    pool = choose(available, 72, rng)
    labels = [{ID: row[ID], "fitness": seen[row[ID]]} for row in pool]
    return encoder.reference, history, pool, labels, {
        "source": "gfp-disclosed-subset", "label_origin": "original ProteinGym DMS scores from saved Stage 6 disclosures",
        "fitness_unit": "original GFP DMS score",
        "source_files_sha256": {p.relative_to(root).as_posix(): file_sha256(p)
                                for p in (root / TRAIN, root / POOL, revealed_path, log_path)},
    }


def run_demo(root, output, dataset="synthetic", seed=SEED, budget=5):
    root, output = root.resolve(), output.resolve()
    base = (root / DEMO_BASE).resolve()
    if base != root / DEMO_BASE or output == base or not output.is_relative_to(base):
        raise ValueError("Demo output must be a new subdirectory of results/demo")
    if dataset not in {"synthetic", "gfp"} or not 1 <= budget <= 10 or seed < 0:
        raise ValueError("Use a supported dataset, a nonnegative seed and a budget between 1 and 10")
    output.mkdir(parents=True, exist_ok=False)
    inputs = output / "inputs"
    reference, history, pool, labels, provenance = synthetic_data(seed) if dataset == "synthetic" else gfp_data(root, seed)
    check_disjoint({"history": history, "candidates": pool})
    for row in [*history, *pool]:
        validate_variant(row, reference)
    for relative in (*PROMPT_FILES.values(), *KNOWLEDGE_PROMPTS.values(), *KNOWLEDGE_FILES, "requirements.txt"):
        target = inputs / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        copyfile(root / relative, target)
    save_csv(inputs / TRAIN, LABELED_FIELDS, history)
    save_csv(inputs / POOL, SEQUENCE_FIELDS, pool)
    save_csv(inputs / LABELS, (ID, "fitness"), labels)
    reference_path = inputs / REFERENCE
    reference_path.parent.mkdir(parents=True, exist_ok=True)
    reference_path.write_text(f">{provenance['source']}\n{reference}\n", encoding="ascii", newline="\n")

    client = MockClient()
    predictor = FitnessPredictor("ridge", reference, MODEL_PARAMS).fit(history)
    protocol = make_protocol(history, inputs, client, seed, ROUNDS, budget, "stage8-demo",
                             input_paths=[p.as_posix() for p in (TRAIN, POOL, REFERENCE)])
    protocol.update(demo_dataset=provenance, source_files_sha256=source_digest(root))
    experiment = output / "experiment"
    run_evolution(inputs, experiment, history, pool, predictor, reference, client, protocol)
    summary = report(experiment)
    info = {**provenance, "mode": "mock", "seed": seed, "rounds": ROUNDS, "budget_per_method_round": budget,
            "initial_variants": len(history), "candidate_variants": len(pool),
            "charged_experiments": summary["charged_experiments"], "external_api_calls": 0,
            "experiment_directory": "experiment"}
    save_json(output / "demo_manifest.json", info)
    (output / "DEMO.md").write_text(
        f"# Offline Mock demonstration\n\nDataset: {info['source']}. Labels: {info['fitness_unit']}.\n\n"
        "This is a small workflow demonstration separate from the formal DeepSeek benchmark. "
        "The GFP subset, if selected, uses candidates whose measurements were already disclosed and is selection-biased.\n",
        encoding="utf-8", newline="\n")
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("synthetic", "gfp"), default="synthetic")
    parser.add_argument("--seed", type=int, default=SEED, help="Fixture sampling and Random arm seed")
    parser.add_argument("--budget", type=int, default=5, help="Simulated measurements per method per round")
    parser.add_argument("--output", type=Path, help="New subdirectory of results/demo")
    args = parser.parse_args()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    try:
        output = (REPO / args.output if args.output else REPO / DEMO_BASE / f"{args.dataset}-{stamp}").resolve()
        info = run_demo(REPO, output, args.dataset, args.seed, args.budget)
    except (OSError, RuntimeError, ValueError, KeyError) as error:
        parser.exit(1, f"Demo stopped: {error}\n")
    print(json.dumps(info, indent=2))
    print(f"Saved Mock-only demo to {output}")


if __name__ == "__main__":
    main()
