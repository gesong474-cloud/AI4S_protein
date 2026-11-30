"""Generate and validate bounded, evidence-linked candidate search decisions."""

from features import ID
from copy import deepcopy
import re

from llm_client import InvalidOutput
from mutation_designer import describe_search, substitution_fields


def obj(fields, optional=()):
    return {"type": "object", "properties": fields, "required": [key for key in fields if key not in optional],
            "additionalProperties": False}


def text_field(limit):
    return {"type": "string", "minLength": 1, "maxLength": limit}


def integer(lower, upper):
    return {"type": "integer", "minimum": lower, "maximum": upper}


def array(items, lower, upper):
    return {"type": "array", "items": items, "minItems": lower, "maxItems": upper, "uniqueItems": True}


SUBS = array({"type": "string", "pattern": "^[ACDEFGHIKLMNPQRSTVWY][1-9][0-9]{0,2}[ACDEFGHIKLMNPQRSTVWY]$"}, 1, 12)
VARIANT_ID = {"type": "string", "pattern": "^[0-9a-f]{64}$"}
EVIDENCE_REFS = array(text_field(80), 0, 8)
STRATEGIES = {
    "combine_substitutions": obj({"preferred_substitutions": SUBS, "min_required_matches": integer(1, 12)}),
    "local_parent_optimization": obj({"parent_variant_ids": array(VARIANT_ID, 1, 5),
                                     "max_hamming_distance": integer(1, 5)}),
    "site_focused_exploration": obj({"target_positions": array(integer(1, 238), 1, 12),
                                    "min_required_matches": integer(1, 12), "preferred_substitutions": SUBS},
                                   optional=("preferred_substitutions",)),
}
HYPOTHESIS_SCHEMA = obj({"hypotheses": array({"oneOf": [
    obj({"hypothesis_id": {"type": "string", "pattern": "^H[1-3]$"}, "hypothesis": text_field(300),
         "strategy": {"const": strategy}, "strategy_parameters": params, "supporting_evidence": EVIDENCE_REFS,
         "exploratory": {"type": "boolean"}, "expected_outcome": text_field(240), "limitations": text_field(300)})
    for strategy, params in STRATEGIES.items()
]}, 1, 3)})
for branch in HYPOTHESIS_SCHEMA["properties"]["hypotheses"]["items"]["oneOf"]:
    branch["properties"]["strategy_parameters"]["properties"]["max_total_mutations"] = integer(1, 15)
    branch["properties"]["mutation_limit_reason"] = text_field(220)

KNOWLEDGE_HYPOTHESIS_SCHEMA = deepcopy(HYPOTHESIS_SCHEMA)
for branch in KNOWLEDGE_HYPOTHESIS_SCHEMA["properties"]["hypotheses"]["items"]["oneOf"]:
    extras = {"knowledge_evidence_ids": array(text_field(80), 1, 8),
              "applied_rule_ids": array({"type": "string", "pattern": "^K(?:0[1-9]|10)$"}, 1, 8),
              "biological_rationale": text_field(370), "knowledge_based_risks": text_field(300)}
    branch["properties"].update(extras)
    branch["required"].extend(extras)

HYPOTHESIS_OUTPUT_TOKENS = 3200
MEMORY_FIELDS = {
    "previous_hypothesis_id": {"type": ["string", "null"], "pattern": "^R[1-9][0-9]*:H[1-3]$"},
    "decision": {"enum": ["retain", "revise", "deprioritize", "new"]},
    "decision_evidence_ids": array(text_field(80), 0, 3),
    "decision_reason": text_field(220),
    "remaining_uncertainty": text_field(180),
}


def validate_hypotheses(hypotheses, evidence, observed, reference):
    seen = set()
    for item in hypotheses:
        label = item["hypothesis_id"]
        if label in seen:
            raise InvalidOutput("duplicate hypothesis identifier")
        seen.add(label)
        ids = item["supporting_evidence"]
        if any(key not in evidence for key in ids):
            raise InvalidOutput("hypothesis cites evidence outside the provided summary")
        cited = [evidence[key] for key in ids]
        strategy, params = item["strategy"], item["strategy_parameters"]
        cap = params.get("max_total_mutations")
        if cap is not None and (not 1 <= cap <= 15 or not item.get("mutation_limit_reason", "").strip()):
            raise InvalidOutput("An optional mutation cap requires a value from 1 to 15 and a decision rationale")
        substitution_positions = {}
        try:
            for token in params.get("preferred_substitutions", []):
                substitution_positions[token] = substitution_fields(token, reference)[1]
        except ValueError as error:
            raise InvalidOutput("hypothesis proposes an invalid reference substitution") from error
        tokens = set(substitution_positions)
        positions = set(params.get("target_positions", []))
        if strategy == "combine_substitutions" and params["min_required_matches"] > len(set(substitution_positions.values())):
            raise InvalidOutput("required substitutions exceed distinct preferred positions")
        if strategy == "site_focused_exploration":
            if (not positions or max(positions) > len(reference)
                    or params["min_required_matches"] > len(positions)
                    or not set(substitution_positions.values()).issubset(positions)):
                raise InvalidOutput("invalid focused-search positions or minimum matches")
            contradicts = re.search(
                r"\b(?:both|all)\s+(?:of\s+)?(?:(?:the|these|listed|preferred|exact|specified)\s+)*"
                r"(?:substitutions\b|[A-Z][1-9][0-9]{0,2}[A-Z]\b)", item["hypothesis"], re.IGNORECASE)
            if len(tokens) > 1 and contradicts:
                raise InvalidOutput("Site search requires any one preferred substitution. Use combine_substitutions to require all.")
        if strategy == "local_parent_optimization":
            parents = set(params["parent_variant_ids"])
            if any(key not in observed for key in parents):
                raise InvalidOutput("parent IDs must be current measured variants")
            # The supplied high-fitness parent records link the choice to experimental evidence.
            if not parents.issubset({row[ID] for row in cited
                                     if row["evidence_id"].startswith(("observed:", "feedback:"))}):
                raise InvalidOutput("local parents must cite their high-fitness observed records")
            continue
        relevant, supported_tokens, supported_positions = set(), set(), set()
        for row in cited:
            choices = set(row.get("substitutions", []))
            if "substitution" in row:
                choices.add(row["substitution"])
            if row["evidence_id"].startswith(("observed:", "feedback:")):
                choices.update(row["mutant"].split(":"))
            sites = {int(token[1:-1]) for token in choices}
            if choices & tokens or sites & positions:
                relevant.add(row["evidence_id"])
                if not row.get("matched_low_support", False):
                    supported_tokens |= choices
                    supported_positions |= sites
        if len(relevant) != len(cited):
            raise InvalidOutput("hypothesis cites evidence unrelated to its selected substitutions or positions")
        if not item["exploratory"]:
            sufficient = (tokens.issubset(supported_tokens) if strategy == "combine_substitutions"
                          else positions.issubset(supported_positions) and tokens.issubset(supported_tokens))
            if not sufficient:
                raise InvalidOutput("unsupported search choices must be marked exploratory")


def validate_feedback_decision(item, memory, evidence):
    previous = {row["hypothesis_id"]: row for row in memory["previous_hypotheses"]}
    prior, decision = item["previous_hypothesis_id"], item["decision"]
    if (decision == "new" and prior is not None) or (decision != "new" and prior not in previous):
        raise InvalidOutput("Feedback decisions must reference a supplied prior hypothesis, or null for new")
    refs = item["decision_evidence_ids"]
    if any(key not in evidence for key in refs):
        raise InvalidOutput("Feedback decisions may cite only supplied experimental evidence IDs")
    if prior is not None:
        same = all(item[key] == previous[prior][key] for key in ("strategy", "strategy_parameters"))
        if same != (decision == "retain"):
            raise InvalidOutput("Retain requires the same search. Revise or deprioritize requires an alternative search")
        relevant = {row["evidence_id"] for row in memory["recent_measurements"] if prior in row["hypothesis_ids"]}
        if relevant and not relevant.intersection(refs):
            raise InvalidOutput("A measured prior hypothesis requires a recent evidence ID attributed to that hypothesis")


def generate_hypotheses(client, instruction, summary, evidence, observed, reference, k, previous=None,
                        knowledge_packet=None, *, round_id=None, feedback=None):
    payload = {
        "objective": "Prioritize GFP variants for future fluorescence experiments", "budget": k,
        "reference_length": len(reference), "evidence": summary, "previous_search_feedback": previous,
    }
    schema = HYPOTHESIS_SCHEMA
    if knowledge_packet is not None:
        payload["knowledge"] = knowledge_packet
        schema = KNOWLEDGE_HYPOTHESIS_SCHEMA
    if round_id is not None:
        payload["evolution_round"] = round_id
        instruction += ("\nSearch parameters define the executable query. Keep the hypothesis text consistent. "
                        "Site search requires the stated number of mutated target sites and any ONE preferred substitution, "
                        "if supplied. Use combine_substitutions when several exact replacements must all match. "
                        "Evidence IDs must be copied verbatim from the supplied records.")
    if feedback is not None:
        payload["recent_experimental_feedback"] = feedback
        schema = deepcopy(schema)
        for branch in schema["properties"]["hypotheses"]["items"]["oneOf"]:
            branch["properties"].update(MEMORY_FIELDS)
            branch["required"].extend(MEMORY_FIELDS)
        instruction += ("\nUse the latest measured results. Return one decision per actionable hypothesis. Retain copies its "
                        "previous strategy and parameters exactly. Revise changes them. Deprioritize identifies a prior "
                        "hypothesis being set aside and proposes the shown alternative search. Use new with a null previous "
                        "ID for a new line of inquiry. Cite exact IDs from recent_measurements when reflecting on its outcome. "
                        "Do not attribute fallback results to a hypothesis. A hypothesis with no measurements is unresolved.")

    def validate(output):
        validate_hypotheses(output["hypotheses"], evidence, observed, reference)
        if feedback is not None:
            for item in output["hypotheses"]:
                validate_feedback_decision(item, feedback, evidence)
        if knowledge_packet is not None:
            from knowledge_retriever import validate_knowledge_hypotheses

            validate_knowledge_hypotheses(output["hypotheses"], knowledge_packet, observed)

    response = client.complete("hypotheses", instruction, payload, schema, max_tokens=HYPOTHESIS_OUTPUT_TOKENS,
                               validate=validate)
    hypotheses = response["hypotheses"]
    if round_id is not None:
        for item in hypotheses:
            item["hypothesis_id"] = f"R{round_id}:{item['hypothesis_id']}"
            item["executable_search"] = describe_search(item["strategy"], item["strategy_parameters"])
            if feedback is None:
                item.update(previous_hypothesis_id=None, decision="new", decision_evidence_ids=[],
                            decision_reason="First round of the experiment.", remaining_uncertainty=item["limitations"])
    return hypotheses
