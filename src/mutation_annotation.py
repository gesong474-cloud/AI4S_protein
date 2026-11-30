"""Deterministic GFP substitution properties on the documented source scales."""

import json
import math
import statistics

from Bio.Align import substitution_matrices

from data_processing import AMINO_ACIDS
from mutation_designer import substitution_fields

KNOWLEDGE_FILES = ("knowledge/amino_acid_properties.json", "knowledge/sources.json", "knowledge/mutation_rules.json")
NUMERIC = ("hydropathy", "numerical_polarity", "molecular_volume")
SPECIAL = "GPC"


class MutationAnnotator:
    def __init__(self, root, reference):
        self.reference = reference
        table, self.sources, rules = [json.loads((root / path).read_text(encoding="utf-8"))
                                      for path in KNOWLEDGE_FILES]
        self.residues = table["amino_acids"]
        if set(self.residues) != set(AMINO_ACIDS):
            raise ValueError("Knowledge table must contain exactly the 20 standard residues")
        for letter, row in self.residues.items():
            if row["one_letter"] != letter or any(not math.isfinite(row[key]) for key in NUMERIC):
                raise ValueError(f"Invalid chemical properties for residue {letter}")
        for key in (*NUMERIC, "blosum62"):
            scale = self.sources["scales"][key]
            if scale["source"] not in self.sources or not scale["unit"]:
                raise ValueError(f"Missing source or scale for {key}")
        self.thresholds = rules["risk_thresholds"]
        self.rules = {r["id"]: r for r in rules["rules"]}
        if len(self.rules) != len(rules["rules"]):
            raise ValueError("Knowledge rule IDs must be unique")
        self.matrix = substitution_matrices.load("BLOSUM62")
        self._cache = {}

    def substitution(self, token):
        if token in self._cache:
            return self._cache[token].copy()
        wt, pos, alt = substitution_fields(token, self.reference)
        before, after = self.residues[wt], self.residues[alt]
        charge = f"{before['charge']} → {after['charge']}" if before["charge"] != after["charge"] else "unchanged"
        reversal = {before["charge"], after["charge"]} == {"positive", "negative"}
        polarity = before["polarity"] != after["polarity"]
        hydro = round(after["hydropathy"] - before["hydropathy"], 10)
        volume = after["molecular_volume"] - before["molecular_volume"]
        flags = [name for name, condition in (
            ("charge_reversal", reversal), ("polarity_change", polarity),
            ("large_hydropathy_change", abs(hydro) >= self.thresholds["absolute_hydropathy_delta"]),
            ("large_volume_change", abs(volume) >= self.thresholds["absolute_volume_delta"]),
            ("special_residue_context", bool(set(SPECIAL).intersection((wt, alt)))),
            ("pH_or_environment_context", bool(set("HCY").intersection((wt, alt)))),
        ) if condition]
        item = {"knowledge_evidence_id": f"mutation_annotation:{token}", "substitution": token, "position": pos,
                "wt": wt, "alt": alt, "charge_change_category": charge, "charge_reversal": reversal,
                "polarity_change": polarity, "delta_hydropathy": hydro, "absolute_hydropathy_delta": abs(hydro),
                "delta_volume": volume, "absolute_volume_delta": abs(volume),
                "aromaticity_change": ("gained" if after["aromatic"] else "lost")
                                      if before["aromatic"] != after["aromatic"] else "unchanged",
                "blosum62": int(self.matrix[wt, alt]), "risks": flags,
                **{f"{side}_{key}": sample[key] for side, sample in (("wt", before), ("alt", after))
                   for key in ("charge", "polarity", "hydropathy", "numerical_polarity", "molecular_volume",
                               "aromatic")},
                **{f"involves_{residue}": residue in (wt, alt) for residue in SPECIAL}}
        self._cache[token] = item
        return item.copy()

    def variant(self, mutant):
        items = [self.substitution(token) for token in mutant.split(":")] if mutant else []
        if len({item["position"] for item in items}) != len(items):
            raise ValueError("Duplicate substitution position in variant")
        return items, aggregate(items)


def aggregate(items):
    count = len(items)
    scores = [item["blosum62"] for item in items]
    return {
        "mutation_count": count, "mean_blosum62": statistics.mean(scores) if count else None,
        "fraction_positive_blosum62": sum(x > 0 for x in scores) / count if count else None,
        "fraction_zero_blosum62": scores.count(0) / count if count else None,
        "fraction_negative_blosum62": sum(x < 0 for x in scores) / count if count else None,
        "charge_reversals": sum(item["charge_reversal"] for item in items),
        "polarity_changes": sum(item["polarity_change"] for item in items),
        "mean_absolute_hydropathy_change": statistics.mean(item["absolute_hydropathy_delta"] for item in items)
                                          if count else None,
        "mean_absolute_volume_change": statistics.mean(item["absolute_volume_delta"] for item in items)
                                       if count else None,
        "special_residue_substitutions": sum(any(item[f"involves_{symbol}"] for symbol in SPECIAL) for item in items),
    }
