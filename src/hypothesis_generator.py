"""Generate and validate bounded, evidence-linked candidate search decisions."""

from features import ID
from llm_client import InvalidOutput
from mutation_designer import substitution_fields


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
        if strategy == "local_parent_optimization":
            parents = set(params["parent_variant_ids"])
            if any(key not in observed for key in parents):
                raise InvalidOutput("parent IDs must be current measured variants")
            # The supplied high-fitness parent records link the choice to experimental evidence.
            if not parents.issubset({row[ID] for row in cited if row["evidence_id"].startswith("observed:")}):
                raise InvalidOutput("local parents must cite their high-fitness observed records")
            continue
        relevant, supported_tokens, supported_positions = set(), set(), set()
        for row in cited:
            choices = set(row.get("substitutions", []))
            if "substitution" in row:
                choices.add(row["substitution"])
            if row["evidence_id"].startswith("observed:"):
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


def generate_hypotheses(client, instruction, summary, evidence, observed, reference, k, previous=None):
    response = client.complete("hypotheses", instruction, {
        "objective": "Prioritize GFP variants for future fluorescence experiments", "budget": k,
        "reference_length": len(reference), "evidence": summary, "previous_search_feedback": previous,
    }, HYPOTHESIS_SCHEMA, max_tokens=2300,
        validate=lambda payload: validate_hypotheses(payload["hypotheses"], evidence, observed, reference))
    return response["hypotheses"]
