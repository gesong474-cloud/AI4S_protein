"""Validate GFP mutations and search the unlabeled, pre-existing candidate pool."""

import hashlib
from collections import defaultdict

import numpy as np

from data_processing import SUBSTITUTION
from features import ID, SEQUENCE_FIELDS, SequenceEncoder


def substitution_fields(token, reference):
    match = SUBSTITUTION.fullmatch(token) if isinstance(token, str) else None
    if not match:
        raise ValueError(f"Invalid amino acid substitution {token!r}")
    wt, pos, alt = match.groups()
    pos = int(pos)
    if not 1 <= pos <= len(reference) or reference[pos - 1] != wt or alt == wt:
        raise ValueError(f"Substitution {token!r} disagrees with the reference")
    return wt, pos, alt


def validate_variant(row, reference):
    sequence = row["sequence"]
    tokens = row["mutant"].split(":") if int(row["mutation_count"]) else []
    replacements = [substitution_fields(token, reference) for token in tokens]
    if len({pos for _, pos, _ in replacements}) != len(replacements):
        raise ValueError(f"Repeated position in {row[ID]}")
    expected = list(reference)
    for _, pos, alt in replacements:
        expected[pos - 1] = alt
    fields = (
        ";".join(str(pos) for _, pos, _ in replacements),
        ";".join(wt for wt, _, _ in replacements),
        ";".join(alt for _, _, alt in replacements),
    )
    if (len(tokens) != int(row["mutation_count"]) or "".join(expected) != sequence
            or fields != tuple(row[key] for key in ("mutation_positions", "wt_amino_acids", "mutant_amino_acids"))
            or hashlib.sha256(sequence.encode("ascii")).hexdigest() != row[ID]):
        raise ValueError(f"Sequence, mutation description, fields or identifier disagree for {row[ID]}")
    return frozenset(tokens), frozenset(pos for _, pos, _ in replacements)


def hamming_distance(left, right):
    if len(left) != len(right):
        raise ValueError("Hamming distance requires sequences of equal length")
    return sum(a != b for a, b in zip(left, right))


class CandidateIndex:
    def __init__(self, pool, history, reference):
        self.rows, self.tokens, self.positions = {}, {}, {}
        self.by_token, self.by_position = defaultdict(set), defaultdict(set)
        self.history, measured = {}, set()
        for row in history:
            validate_variant(row, reference)
            if row[ID] in self.history or row["sequence"] in measured:
                raise ValueError("Duplicate measured variant in the current history")
            self.history[row[ID]] = row
            measured.add(row["sequence"])
        self.pool_size = len(pool)
        self.excluded_measured = 0
        visited = set()
        for row in pool:
            if set(row) != set(SEQUENCE_FIELDS):
                raise ValueError("Candidate schema must be the exact unlabeled field allowlist")
            tokens, positions = validate_variant(row, reference)
            key = row[ID]
            if key in visited:
                raise ValueError("Duplicate candidate sequence or ID")
            visited.add(key)
            if key in self.history or row["sequence"] in measured:
                self.excluded_measured += 1
                continue
            self.rows[key], self.tokens[key], self.positions[key] = row, tokens, positions
            for token in tokens:
                self.by_token[token].add(key)
            for pos in positions:
                self.by_position[pos].add(key)
        self._sequence_bytes = None


def search_by_substitutions(index, preferred_substitutions, min_required_matches):
    preferred = set(preferred_substitutions)
    possibilities = set().union(*(index.by_token[token] for token in preferred))
    return {key for key in possibilities if len(index.tokens[key] & preferred) >= min_required_matches}


def search_by_parent_distance(index, parent_variant_ids, max_hamming_distance):
    if any(key not in index.history for key in parent_variant_ids):
        raise ValueError("Parent must be an observed variant")
    if not index.rows:
        return set()
    if index._sequence_bytes is None:
        sequences = [row["sequence"] for row in index.rows.values()]
        index._sequence_bytes = np.frombuffer("".join(sequences).encode("ascii"), dtype=np.uint8).reshape(
            len(sequences), len(sequences[0]))
    matched = np.zeros(len(index.rows), dtype=bool)
    for parent in parent_variant_ids:
        sequence = np.frombuffer(index.history[parent]["sequence"].encode("ascii"), dtype=np.uint8)
        matched |= np.count_nonzero(index._sequence_bytes != sequence, axis=1) <= max_hamming_distance
    return {key for key, keep in zip(index.rows, matched) if keep}


def search_by_target_positions(index, target_positions, min_required_matches, preferred_substitutions=()):
    target = set(target_positions)
    preferred = set(preferred_substitutions)
    possibilities = set().union(*(index.by_position[pos] for pos in target))
    return {key for key in possibilities if len(index.positions[key] & target) >= min_required_matches
            and (not preferred or index.tokens[key] & preferred)}


SEARCH = {"combine_substitutions": search_by_substitutions,
          "local_parent_optimization": search_by_parent_distance,
          "site_focused_exploration": search_by_target_positions}


def merge_and_deduplicate_candidates(hypotheses, index):
    matched, counts = defaultdict(list), []
    for hypothesis in hypotheses:
        name = hypothesis["strategy"]
        params = dict(hypothesis["strategy_parameters"])
        cap = params.pop("max_total_mutations", None)
        ids = SEARCH[name](index, **params)
        if cap is not None:
            if not 1 <= cap <= 15:
                raise ValueError("Invalid maximum total mutation count")
            ids = {key for key in ids if len(index.tokens[key]) <= cap}
        counts.append({"hypothesis_id": hypothesis["hypothesis_id"], "strategy": name,
                       "matched_count": len(ids), "failure_reason": None if ids else "no exact matches"})
        for key in ids:
            matched[key].append((hypothesis["hypothesis_id"], name))
    return dict(matched), counts
