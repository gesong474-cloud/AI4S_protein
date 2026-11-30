"""Typed lightweight graph populated from general chemistry and observed history."""

import json
import math
from collections import Counter

import networkx as nx

from data_processing import write_csv, write_json
from features import ID
from mutation_designer import validate_variant


def build_graph(annotator, history, analysis):
    graph = nx.DiGraph()

    def node(key, kind, label=None, **attrs):
        graph.add_node(key, kind=kind, label=label or key, **attrs)

    def edge(left, relation, right, **attrs):
        graph.add_edge(left, right, relation=relation, **attrs)

    properties = {"charge": "charge", "polarity": "polarity", "hydropathy": "hydropathy",
                  "numeric_polarity": "numerical_polarity", "volume": "molecular_volume", "aromatic": "aromatic"}
    for feature in properties:
        node(f"property:{feature}", "Property", feature)
    for residue, record in annotator.residues.items():
        amino = f"aa:{residue}"
        node(amino, "AminoAcid", record["three_letter"])
        for feature, field in properties.items():
            edge(amino, "has_property", f"property:{feature}", value=str(record[field]))
    for pos, wt in enumerate(annotator.reference, 1):
        node(f"position:{pos}", "Position", f"{wt}{pos}")
    for code, rule in annotator.rules.items():
        rule_id = f"rule:{code}"
        node(rule_id, "KnowledgeRule", code, rule_type=rule["type"])
        for feature in rule["applies_to"]:
            target = f"property:{feature}"
            if target not in graph:
                node(target, "Property", feature)
            edge(rule_id, "applies_to", target)
    for record in sorted(history, key=lambda row: row[ID]):
        tokens, _ = validate_variant(record, annotator.reference)
        original = record[ID]
        if f"variant:{original}" in graph:
            raise ValueError("Duplicate observed variant in knowledge graph")
        variant, observed = f"variant:{original}", f"observation:{original}"
        node(variant, "ObservedVariant", record["mutant"], mutation_count=int(record["mutation_count"]))
        value = float(record["fitness"])
        if not math.isfinite(value):
            raise ValueError("Graph observations require a finite measured fitness")
        node(observed, "ExperimentalObservation", "Measured fitness", fitness=value,
             evidence_type="independent_single" if len(tokens) == 1 else "measured_variant")
        edge(variant, "has_measured_fitness", observed)
        for token in sorted(tokens):
            mutation = f"mutation:{token}"
            if mutation not in graph:
                item = annotator.substitution(token)
                node(mutation, "Mutation", token, blosum62=item["blosum62"])
                edge(mutation, "occurs_at", f"position:{item['position']}")
                edge(mutation, "substitutes_from", f"aa:{item['wt']}")
                edge(mutation, "substitutes_to", f"aa:{item['alt']}")
            edge(variant, "contains", mutation)
    for record in (*analysis["substitution_associations"], *analysis["observed_pair_cooccurrences"]):
        tokens = record.get("substitutions") or [record["substitution"]]
        if any(f"mutation:{token}" not in graph for token in tokens):
            raise ValueError("Association was not derived from the supplied observed history")
        key = f"association:{record['evidence_id']}"
        annotation = {"support": record["n"], "evidence_type": "exact_count_association"
                      if "substitution" in record else "observed_pair_presence"}
        if record.get("matched_delta") is not None:
            annotation["matched_delta"] = record["matched_delta"]
        node(key, "StatisticalAssociation", "Observed association", **annotation)
        for token in tokens:
            edge(f"mutation:{token}", "associated_with", key)
    return graph


def query(graph, *, substitution=None, position=None, observed_variant_id=None, limit=16):
    keys = [f"{prefix}:{value}" for prefix, value in
            (("mutation", substitution), ("position", position), ("variant", observed_variant_id)) if value is not None]
    if len(keys) != 1 or limit < 1:
        raise ValueError("Provide exactly one query target and a positive result limit")
    target = keys[0]
    if target not in graph:
        return []
    results = [(a, data["relation"], b) for a, b, data in graph.out_edges(target, data=True)]
    results.extend((a, data["relation"], b) for a, b, data in graph.in_edges(target, data=True))
    return sorted(results, key=lambda relation: (relation[1] == "contains", relation))[:limit]


def export_graph(graph, output):
    def json_value(attrs, excluded):
        return json.dumps({key: value for key, value in attrs.items() if key not in excluded}, ensure_ascii=False)

    write_csv(output / "knowledge_graph_nodes.csv", ("node_id", "kind", "label", "properties"), (
        {"node_id": key, "kind": attrs["kind"], "label": attrs["label"],
         "properties": json_value(attrs, {"kind", "label"})} for key, attrs in graph.nodes(data=True)))
    write_csv(output / "knowledge_graph_edges.csv", ("source", "relation", "target", "properties"), (
        {"source": a, "relation": attrs["relation"], "target": b, "properties": json_value(attrs, {"relation"})}
        for a, b, attrs in graph.edges(data=True)))
    nx.write_graphml(graph, output / "knowledge_graph.graphml")
    summary = {"nodes": graph.number_of_nodes(), "edges": graph.number_of_edges(),
               "node_types": dict(Counter(data["kind"] for _, data in graph.nodes(data=True))),
               "relations": dict(Counter(data["relation"] for _, _, data in graph.edges(data=True)))}
    write_json(output / "knowledge_graph_summary.json", summary)
    return summary
