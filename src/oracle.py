"""Isolated benchmark Oracle. Invoke by subprocess with an already locked experiment directory."""

import argparse
import csv
import hashlib
import io
import math
from pathlib import Path

from data_processing import file_sha256
from evolution_files import (METHODS, RECEIPT_FIELDS, exclusive, load_csv, load_json, load_locked,
                             load_receipt, round_path, save_csv, save_json)
from features import ID, SEQUENCE_FIELDS


def read_labels(path, legal_ids):
    contents = path.read_bytes()
    reader = csv.DictReader(io.StringIO(contents.decode("utf-8-sig")))
    if reader.fieldnames != [ID, "fitness"]:
        raise ValueError("Unexpected Oracle label schema")
    labels = {}
    for row in reader:
        key, score = row[ID], row["fitness"]
        if None in row or score is None or key not in legal_ids or key in labels or not math.isfinite(float(score)):
            raise ValueError("Invalid or duplicated Oracle label or ID")
        labels[key] = score
    if labels.keys() != legal_ids:
        raise ValueError("Oracle IDs do not map one-to-one to candidate IDs")
    return labels, hashlib.sha256(contents).hexdigest()


def evaluate(root, output, method, number):
    """Commit one immutable receipt. Replaying a paid request returns the same receipt."""
    with exclusive(output / ".oracle.lock"):
        protocol = load_json(output / "experiment_protocol.json")
        if (tuple(protocol["method_order"]) != METHODS or method not in METHODS
                or not 1 <= number <= protocol["rounds"] or not 1 <= protocol["budget_per_round"] <= 20):
            raise ValueError("Invalid Oracle method, round, or per-round budget")
        # Enforce the four-arm locking barrier even if this process is invoked directly.
        locks = {arm: load_locked(output, arm, number, protocol)[1] for arm in METHODS}
        manifest = locks[method]
        receipt = round_path(output, method, number) / "oracle_results.csv"
        if receipt.exists():
            load_receipt(receipt, method, number, manifest)
            return "existing_receipt"
        legal_path = root / "data/splits/candidate_pool.csv"
        if file_sha256(legal_path) != protocol["input_files_sha256"]["data/splits/candidate_pool.csv"]:
            raise ValueError("Candidate pool changed after protocol lock")
        candidates = load_csv(legal_path, SEQUENCE_FIELDS)
        legal_ids = {row[ID] for row in candidates}
        chosen = set(manifest["variant_ids"])
        if (len(legal_ids) != len(candidates)
                or any(not set(lock["variant_ids"]).issubset(legal_ids) for lock in locks.values())):
            raise ValueError("The locked request contains an ID outside the candidate pool")
        prior_ids = set()
        for previous in range(1, number):
            old = load_locked(output, method, previous, protocol)[1]
            records = load_receipt(round_path(output, method, previous) / "oracle_results.csv", method, previous, old)
            prior = {row[ID] for row in records}
            if prior_ids & prior or not prior.issubset(legal_ids):
                raise ValueError("An earlier Oracle receipt violates the method's budget ledger")
            prior_ids |= prior
        if chosen & prior_ids:
            raise ValueError("The method already measured at least one requested candidate")
        labels, digest = read_labels(root / "data/splits/oracle_labels.csv", legal_ids)
        integrity = output / "oracle_integrity.json"
        audit = {"oracle_sha256": digest, "candidate_id_count": len(legal_ids), "one_to_one": True,
                 "protocol_sha256": file_sha256(output / "experiment_protocol.json"), "first_access_round": 1}
        if integrity.exists():
            if load_json(integrity) != audit:
                raise ValueError("Oracle data changed during the locked experiment")
        else:
            if number != 1:
                raise ValueError("Missing initial Oracle integrity seal")
            save_json(integrity, audit)
        records = [{"method": method, "round": number, ID: key, "fitness": labels[key],
                    "recommendation_sha256": manifest["recommendation_sha256"]} for key in manifest["variant_ids"]]
        save_csv(receipt, RECEIPT_FIELDS, records)
        return "new_receipt"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--method", required=True, choices=METHODS)
    parser.add_argument("--round", required=True, type=int)
    args = parser.parse_args()
    try:
        print(evaluate(args.root, args.output, args.method, args.round))
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Oracle request rejected: {error}\n")


if __name__ == "__main__":
    main()
