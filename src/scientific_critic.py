"""Check recommendations and obtain bounded, attributed scientific review."""

import math
import re
from copy import deepcopy

from data_processing import AMINO_ACIDS
from features import ID
from hypothesis_generator import EVIDENCE_REFS, VARIANT_ID, array, obj, text_field
from llm_client import InvalidOutput
from mutation_designer import hamming_distance, validate_variant

REVIEW_SCHEMA = obj({"reviews": array(obj({
    ID: VARIANT_ID, "scientific_rationale": text_field(300), "supporting_evidence": EVIDENCE_REFS,
    "potential_risks": text_field(260), "limitations": text_field(260),
}), 1, 20)})
KNOWLEDGE_REVIEW_SCHEMA = deepcopy(REVIEW_SCHEMA)
REVIEW_KNOWLEDGE_FIELDS = {
    "knowledge_evidence_ids": array(text_field(80), 1, 8),
    "applied_rule_ids": array({"type": "string", "pattern": "^K(?:0[1-9]|10)$"}, 1, 8),
    "knowledge_based_risks": text_field(340),
}
review_items = KNOWLEDGE_REVIEW_SCHEMA["properties"]["reviews"]["items"]
review_items["properties"].update(REVIEW_KNOWLEDGE_FIELDS)
review_items["required"].extend(REVIEW_KNOWLEDGE_FIELDS)
CRITIC_OUTPUT_TOKENS = 8500
MUTATION_MENTION = re.compile(rf"\b[{AMINO_ACIDS}][1-9][0-9]{{0,2}}[{AMINO_ACIDS}]\b", re.IGNORECASE)
SCORE_CLAIM = re.compile(r"\b(?:fitness|score|fluorescence)\s*(?:of |is |was |[:=]\s*)[-+]?\d", re.IGNORECASE)


def validate_recommendations(rows, index, hypotheses, reference, matches, k):
    if len(rows) != k or len({row[ID] for row in rows}) != k or len({row["sequence"] for row in rows}) != k:
        raise ValueError("Expected exactly k unique recommendation IDs and sequences")
    known = {item["hypothesis_id"]: item["strategy"] for item in hypotheses}
    for row in rows:
        key = row[ID]
        if (key not in index.rows or key in index.history
                or row["sequence"] != index.rows[key]["sequence"]):
            raise ValueError("Recommended variant is outside the unmeasured candidate pool")
        validate_variant({**index.rows[key], **row}, reference)
        if not math.isfinite(row["predicted_fitness"]):
            raise ValueError("Recommended fitness is non-finite")
        source = row["selection_source"]
        links = list(zip(row["matched_hypothesis_ids"], row["matched_strategies"], strict=True))
        if (source not in {"hypothesis", "fallback"}
                or links != matches.get(key, [])
                or any(known.get(hypothesis) != strategy for hypothesis, strategy in links)
                or bool(links) != (source == "hypothesis")):
            raise ValueError("Recommended candidate has invalid hypothesis provenance")
    return {"sequence_length": "passed", "standard_amino_acids": "passed",
            "mutation_description": "passed", "unmeasured_pool_membership": "passed",
            "unique_recommendations": "passed", "finite_predictions": "passed", "hypothesis_provenance": "passed"}


def validate_reviews(reviews, allowed, candidate_tokens, *, bounded=False):
    ids = [item[ID] for item in reviews]
    if len(ids) != len(allowed) or set(ids) != set(allowed):
        raise InvalidOutput("critic must review each original recommendation exactly once")
    for item in reviews:
        key = item[ID]
        if not set(item["supporting_evidence"]).issubset(allowed[key]):
            raise InvalidOutput("critic cites evidence outside the recommendation's hypothesis references")
        for field in ("scientific_rationale", "potential_risks", "limitations", "knowledge_based_risks"):
            mentioned = {token.upper() for token in MUTATION_MENTION.findall(item.get(field, ""))}
            if not mentioned.issubset(candidate_tokens[key]):
                raise InvalidOutput("critic prose must name only substitutions present in the candidate")
            if bounded and SCORE_CLAIM.search(item.get(field, "")):
                raise InvalidOutput("critic prose must omit numeric fitness and fluorescence claims")


def candidate_evidence(candidate, hypothesis, evidence, index):
    params = hypothesis["strategy_parameters"]
    strategy = hypothesis["strategy"]
    tokens = index.tokens[candidate[ID]]
    sites = index.positions[candidate[ID]]
    for key in hypothesis["supporting_evidence"]:
        record = evidence[key]
        if strategy == "local_parent_optimization":
            parent = record.get(ID)
            if (parent in params["parent_variant_ids"] and hamming_distance(
                    candidate["sequence"], index.history[parent]["sequence"]) <= params["max_hamming_distance"]):
                yield key
            continue
        choices = set(record.get("substitutions", []))
        if "substitution" in record:
            choices.add(record["substitution"])
        if key.startswith(("observed:", "feedback:")):
            choices.update(record["mutant"].split(":"))
        if strategy == "combine_substitutions":
            if key.startswith("pair:"):
                if choices.issubset(tokens) and choices.intersection(params["preferred_substitutions"]):
                    yield key
            elif choices.intersection(tokens).intersection(params["preferred_substitutions"]):
                yield key
        elif {int(token[1:-1]) for token in choices}.intersection(sites).intersection(params["target_positions"]):
            yield key


def review_recommendations(client, instruction, recommendations, hypotheses, evidence, index, knowledge_packet=None,
                           *, bounded=False):
    known = {item["hypothesis_id"]: item for item in hypotheses}
    allowed = {row[ID]: sorted({key for label in row["matched_hypothesis_ids"]
                                for key in candidate_evidence(row, known[label], evidence, index)})
               for row in recommendations}
    if bounded:
        allowed = {key: values[:3] for key, values in allowed.items()}
        used = {label for row in recommendations for label in row["matched_hypothesis_ids"]}
        hypotheses = [{key: row[key] for key in ("hypothesis_id", "hypothesis", "strategy", "executable_search")}
                      for row in hypotheses if row["hypothesis_id"] in used]
    cited = {key for keys in allowed.values() for key in keys}
    payload = {
        "recommendations": [{**{key: row[key] for key in (ID, "mutant", "mutation_count", "predicted_fitness",
                                                          "matched_hypothesis_ids", "selection_source")},
                             "allowed_evidence": allowed[row[ID]]} for row in recommendations],
        "hypotheses": hypotheses,
        "evidence": {key: evidence[key] for key in sorted(cited)},
    }
    schema = REVIEW_SCHEMA
    if knowledge_packet is not None:
        payload["knowledge"] = knowledge_packet
        schema = KNOWLEDGE_REVIEW_SCHEMA
    if bounded:
        schema = deepcopy(schema)
        reviews = schema["properties"]["reviews"]
        reviews["minItems"] = reviews["maxItems"] = len(recommendations)
        for name, field in reviews["items"]["properties"].items():
            if "maxLength" in field and name != ID:
                field["maxLength"] = 180
            if "maxItems" in field:
                field["maxItems"] = 3

    def validate(result):
        validate_reviews(result["reviews"], allowed, {key: index.tokens[key] for key in allowed}, bounded=bounded)
        if knowledge_packet is not None:
            from knowledge_retriever import validate_knowledge_reviews

            validate_knowledge_reviews(result["reviews"], knowledge_packet)

    response = client.complete("critic", instruction, payload, schema, max_tokens=CRITIC_OUTPUT_TOKENS,
                               validate=validate)
    by_id = {row[ID]: row for row in response["reviews"]}
    return [by_id[row[ID]] for row in recommendations]
