"""Select attributable, bounded chemistry and experimentally grounded graph evidence."""

from features import ID
from knowledge_graph import build_graph, query
from llm_client import InvalidOutput
from mutation_annotation import MutationAnnotator

PARENT = "local_parent_optimization"
COMBINE = "combine_substitutions"
RULE_SCOPE = {"K06": {PARENT}, "K08": {COMBINE}}
LIMITATIONS = ["BLOSUM62 is a block-alignment log-odds score.",
               "Chemical risks and count cutoffs are optional heuristics.",
               "Observed associations can depend on background.",
               "This workflow has no measured wild-type score or candidate measurements."]


def tokens_from(row):
    return set(row["mutant"].split(":")) if row.get("mutant") else set()


class KnowledgeRetriever:
    def __init__(self, root, reference):
        self.annotator = MutationAnnotator(root, reference)
        self.graph = None
        self.high_direct_substitutions = set()

    def bind_history(self, history, analysis):
        self.graph = build_graph(self.annotator, history, analysis)
        self.high_direct_substitutions = {row["substitution"] for row in analysis["independent_single_mutations"]
                                          if row["experimental_fitness"] >= analysis["fitness_threshold"]}

    def annotations(self, tokens):
        fields = ("position", "wt", "alt", "blosum62", "delta_hydropathy", "delta_volume", "charge_reversal",
                  "polarity_change", "aromaticity_change", "risks")
        items = (self.annotator.substitution(token) for token in sorted(tokens))
        return {item["knowledge_evidence_id"]: [item[key] for key in fields] for item in items}

    def packet_rules(self, codes):
        return {f"rule:{code}": self.annotator.rules[code]["description"] for code in codes}

    def for_hypotheses(self, summary, feedback=None):
        records = [*summary["associations"], *summary.get("negative_associations", []), *summary["singles"]]
        by_mutation = {}
        for record in records:
            token = record.get("substitution", record.get("mutant"))
            by_mutation.setdefault(token, []).append(record["evidence_id"])
        parents = summary["top"][:4]
        for parent in parents:
            for token in tokens_from(parent):
                by_mutation.setdefault(token, []).append(parent["evidence_id"])
        for row in (feedback or {}).get("recent_measurements", [])[:4]:
            for token in tokens_from(row):
                by_mutation.setdefault(token, []).append(row["evidence_id"])
        tokens = set(by_mutation)
        residues = {token[0] for token in tokens} | {token[-1] for token in tokens}
        return {
            "amino_acid_fields": ["charge", "polarity", "hydropathy", "numerical_polarity", "molecular_volume",
                                  "aromatic", "chemical_groups", "notes"],
            "amino_acids": {f"aa:{a}": [self.annotator.residues[a][key] for key in
                           ("charge", "polarity", "hydropathy", "numerical_polarity", "molecular_volume",
                            "aromatic", "chemical_groups", "notes")] for a in sorted(residues)},
            "properties": {"property:hydropathy": "Kyte–Doolittle index",
                           "property:volume": "Grantham Table 1 v units",
                           "property:polarity": "Qualitative functional group category. Numeric values use Grantham p.",
                           "property:blosum62": "Henikoff block-alignment substitution log odds",
                           "property:charge": "Nominal charge near neutral pH. Histidine, cysteine and tyrosine depend on environment."},
            "mutation_fields": ["position", "wt", "alt", "blosum62", "delta_hydropathy", "delta_volume",
                                "charge_reversal", "polarity_change", "aromaticity_change", "risks"],
            "mutations": self.annotations(tokens),
            "rules": self.packet_rules(code for code in self.annotator.rules if code.startswith("K")),
            "rule_scopes": {code: sorted(s) for code, s in RULE_SCOPE.items()},
            "experimental_references": by_mutation,
            "high_direct_single_evidence": {
                row["substitution"]: row["evidence_id"] for row in summary["singles"]
                if row["substitution"] in self.high_direct_substitutions
            } | {
                row["mutant"]: row["evidence_id"] for row in (feedback or {}).get("recent_measurements", [])
                if int(row["mutation_count"]) == 1 and row["mutant"] in tokens
                and row["mutant"] in self.high_direct_substitutions
            },
            "positive_matched_substitutions": sorted({row["substitution"] for row in summary["associations"]
                                                     if (row["matched_delta"] or 0) > 0
                                                     and not row["matched_low_support"]}),
            "graph_relations": [triple for token in list(by_mutation)[:8] for triple in
                                query(self.graph, substitution=token, limit=4)],
            "limitations": LIMITATIONS,
        }

    def for_critic(self, recommendations, hypotheses):
        tokens = set().union(*(tokens_from(row) for row in recommendations))
        annotations = self.annotations(tokens)
        by_id = {h["hypothesis_id"]: h for h in hypotheses}
        codes = {"K03", "K04", "K07", "K09", "K10"}
        allowed = {}
        for row in recommendations:
            used = {rule for label in row["matched_hypothesis_ids"] for rule in by_id[label]["applied_rule_ids"]}
            if not (tokens_from(row) & self.high_direct_substitutions):
                used.discard("K01")
            codes.update(used)
            allowed[row[ID]] = sorted({f"mutation_annotation:{token}" for token in tokens_from(row)}
                                      | {f"rule:{rule}" for rule in used | {"K03", "K04", "K07", "K09", "K10"}})
        return {
            "mutation_fields": ["position", "wt", "alt", "blosum62", "delta_hydropathy", "delta_volume",
                                "charge_reversal", "polarity_change", "aromaticity_change", "risks"],
            "mutations": annotations, "rules": self.packet_rules(sorted(codes)),
            "allowed_by_candidate": allowed, "limitations": LIMITATIONS,
        }


def check_rule_ids(codes, rules):
    if any(f"rule:{code}" not in rules for code in codes):
        raise InvalidOutput("Knowledge rule IDs must match the supplied soft rules")


def validate_knowledge_hypotheses(hypotheses, packet, observed):
    for item in hypotheses:
        strategy, params = item["strategy"], item["strategy_parameters"]
        known_tokens = set(params.get("preferred_substitutions", []))
        for parent in params.get("parent_variant_ids", []):
            known_tokens |= tokens_from(observed[parent])
        positions = set(params.get("target_positions", []))
        matching = {eid: values for eid, values in packet["mutations"].items()
                    if eid.removeprefix("mutation_annotation:") in known_tokens
                    or values[0] in positions}
        residues = {f"aa:{v[i]}" for v in matching.values() for i in (1, 2)}
        rules = item["applied_rule_ids"]
        check_rule_ids(rules, packet["rules"])
        cited_rules = {f"rule:{code}" for code in rules}
        allowed = set(matching) | (residues & packet["amino_acids"].keys()) | cited_rules
        if matching:
            allowed |= packet["properties"].keys()
        if not set(item["knowledge_evidence_ids"]).issubset(allowed):
            raise InvalidOutput("Knowledge citations must be supplied IDs relevant to the proposed choices")
        if any(code in RULE_SCOPE and strategy not in RULE_SCOPE[code] for code in rules):
            raise InvalidOutput("The parent rule is for parent search and the combination rule is for combination search")
        high_singles = packet.get("high_direct_single_evidence", {})
        if "K01" in rules and not any(high_singles.get(eid.removeprefix("mutation_annotation:"))
                                       in item.get("supporting_evidence", []) for eid in matching):
            raise InvalidOutput("K01 requires a cited relevant independently measured single above or at the high-fitness threshold")
        # K02 needs a positive exact-count comparison, not merely a low-support association ID.
        if "K02" in rules and not any(eid.removeprefix("mutation_annotation:")
                                       in packet["positive_matched_substitutions"] for eid in matching):
            raise InvalidOutput("K02 requires an applicable positive matched association")


def validate_knowledge_reviews(reviews, packet):
    for item in reviews:
        allowed = set(packet["allowed_by_candidate"][item[ID]])
        applied = {f"rule:{code}" for code in item["applied_rule_ids"]}
        if not (set(item["knowledge_evidence_ids"]) | applied).issubset(allowed):
            raise InvalidOutput("Critic knowledge citations must apply to the actual candidate")
