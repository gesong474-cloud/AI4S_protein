"""Durable file boundaries shared by the experiment runner and Oracle."""

import csv
import json
import os
from contextlib import contextmanager
from uuid import uuid4

from data_processing import file_sha256
from features import ID

METHODS = ("random", "model_only", "llm_agent", "knowledge_agent")
LOCK_FIELDS = ("rank", ID, "mutant", "sequence", "mutation_count", "predicted_fitness",
               "selection_source", "hypothesis_ids", "strategies")
RECEIPT_FIELDS = ("method", "round", ID, "fitness", "recommendation_sha256")


@contextmanager
def atomic_path(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        yield temporary
        with temporary.open("rb+") as handle:
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def save_json(path, payload):
    with atomic_path(path) as target:
        target.write_text(json.dumps(payload, allow_nan=False, indent=2) + "\n", encoding="utf-8", newline="\n")


def save_csv(path, fields, rows):
    with atomic_path(path) as target, target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, ensure_ascii=False) if isinstance(value, (list, dict)) else value
                             for key, value in row.items()})


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_csv(path, expected=None):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if expected is not None and tuple(reader.fieldnames or ()) != tuple(expected):
            raise ValueError(f"Unexpected columns in {path.name}")
        result = list(reader)
        if any(None in row or None in row.values() for row in result):
            raise ValueError(f"Malformed CSV record in {path.name}")
        return result


@contextmanager
def exclusive(path):
    """Process-scoped nonblocking lock. The OS releases it if the process exits."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as handle:
        if os.name == "nt":
            import msvcrt

            if handle.seek(0, os.SEEK_END) == 0:
                handle.write(b"0")
                handle.flush()
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            try:
                yield
            finally:
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            yield


def round_path(output, method, number):
    return output / method / f"round_{number}"


def load_locked(output, method, number, protocol):
    directory = round_path(output, method, number)
    manifest = load_json(directory / "recommendation_manifest.json")
    table = directory / "locked_recommendations.csv"
    core = {"method": method, "round": number, "count": protocol["budget_per_round"],
            "protocol_sha256": file_sha256(output / "experiment_protocol.json"),
            "recommendation_sha256": file_sha256(table),
            "selection_sha256": file_sha256(directory / "selection_trace.json")}
    if any(manifest.get(field) != value for field, value in core.items()):
        raise ValueError(f"Broken recommendation lock for {method}, round {number}")
    rows = load_csv(table, LOCK_FIELDS)
    ids = [row[ID] for row in rows]
    if (len(rows) != core["count"] or len(set(ids)) != len(rows) or manifest.get("variant_ids") != ids
            or [row["rank"] for row in rows] != [str(i) for i in range(1, len(rows) + 1)]):
        raise ValueError(f"Locked IDs/count/ranks disagree for {method}, round {number}")
    return rows, manifest


def load_receipt(path, method, number, manifest):
    rows = load_csv(path, RECEIPT_FIELDS)
    if ([row[ID] for row in rows] != manifest["variant_ids"]
            or any(row["method"] != method or row["round"] != str(number)
                   or row["recommendation_sha256"] != manifest["recommendation_sha256"] for row in rows)):
        raise ValueError(f"Oracle receipt disagrees with the locked request for {method}, round {number}")
    return rows
