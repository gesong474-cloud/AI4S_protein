"""Bounded JSON-only access to an explicitly configured chat completions endpoint."""

import json
import os
import time
from dataclasses import dataclass, field
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from jsonschema import Draft202012Validator

INPUT_LIMIT = 48_000
MAX_RESPONSE_BYTES = 320_000
MAX_TRIES = 3


class LLMError(RuntimeError):
    pass


class InvalidOutput(ValueError):
    pass


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


@dataclass(frozen=True)
class LLMConfig:
    base_url: str
    model: str
    api_key: str = field(repr=False)
    timeout_seconds: float = 90.0

    @classmethod
    def from_environment(cls):
        names = ("LLM_API_KEY", "LLM_BASE_URL", "LLM_MODEL")
        key, url, model = (os.environ.get(name, "").strip() for name in names)
        missing = [name for name, value in zip(names, (key, url, model)) if not value]
        if missing:
            raise LLMError(f"Missing real API configuration: {', '.join(missing)}")
        if not model.isprintable() or len(model) > 160 or key in model or key in url:
            raise LLMError("Invalid LLM endpoint or model configuration")
        site = urlsplit(url)
        loopback = site.hostname in {"localhost", "127.0.0.1", "::1"}
        if ((site.scheme != "https" and not (site.scheme == "http" and loopback))
                or not site.hostname or site.username or site.password or site.query or site.fragment):
            raise LLMError("LLM_BASE_URL must be HTTPS or loopback HTTP, without credentials, query or fragment")
        return cls(url.rstrip("/"), model, key)


def parse_structured(text, schema):
    def unique_keys(items):
        result = {}
        for key, value in items:
            if key in result:
                raise InvalidOutput("duplicate JSON object key")
            result[key] = value
        return result

    def reject_number(_):
        raise InvalidOutput("invalid JSON number")

    try:
        parsed = json.loads(text, object_pairs_hook=unique_keys, parse_constant=reject_number)
    except (json.JSONDecodeError, RecursionError) as error:
        raise InvalidOutput("invalid JSON response") from error
    error = next(Draft202012Validator(schema).iter_errors(parsed), None)
    if error:
        raise InvalidOutput(f"JSON schema rejected the response ({error.validator})")
    return parsed


class BaseClient:
    def __init__(self, mode, provider, model):
        self.mode, self.provider, self.model = mode, provider, model
        self.calls = []
        self.on_call = None

    def record_call(self, call):
        self.calls.append(call)
        if self.on_call is not None:
            self.on_call(call)

    def complete(self, phase, instruction, payload, schema, *, max_tokens, validate):
        user_text = json.dumps({"input": payload, "response_schema": schema}, ensure_ascii=True,
                               allow_nan=False, separators=(",", ":"))
        initial = len(instruction.encode("utf-8")) + len(user_text.encode("utf-8"))
        if initial > INPUT_LIMIT:
            raise LLMError(f"{phase} exceeds the bounded prompt input budget ({initial} bytes)")
        correction = ""
        for attempt in range(1, MAX_TRIES + 1):
            messages = [{"role": "system", "content": instruction + correction},
                        {"role": "user", "content": user_text}]
            if initial + len(correction.encode("utf-8")) > INPUT_LIMIT:
                raise LLMError(f"{phase} retry exceeds the same {INPUT_LIMIT}-byte input limit")
            started = time.perf_counter()
            call = {"phase": phase, "attempt": attempt, "mode": self.mode, "provider": self.provider,
                    "configured_model": self.model, "temperature": 0, "max_tokens": max_tokens,
                    "response_format": "json_object", "input_bytes": initial + len(correction.encode("utf-8"))}
            if self.provider == "api.deepseek.com":
                call["thinking"] = "disabled"
            try:
                raw, used_model, usage = self.request(phase, messages, payload, max_tokens)
                call.update(returned_model=used_model, usage=usage)
                parsed = parse_structured(raw, schema)
                validate(parsed)
            except InvalidOutput as error:
                call.update(status="invalid_output", error=str(error))
                correction = ("\nYour prior answer did not validate. Correct this issue and return the requested JSON: "
                              + str(error))
            except LLMError as error:
                call.update(status="api_error", error=str(error))
            else:
                call.update(status="ok", elapsed_seconds=time.perf_counter() - started)
                self.record_call(call)
                return parsed
            call["elapsed_seconds"] = time.perf_counter() - started
            self.record_call(call)
            if call["status"] == "api_error" and self.mode == "llm" and attempt < MAX_TRIES:
                time.sleep(0.5 * 2 ** (attempt - 1))
        raise LLMError(f"{phase} failed after {MAX_TRIES} attempts: {self.calls[-1]['error']}")


class APIClient(BaseClient):
    def __init__(self, config):
        super().__init__("llm", urlsplit(config.base_url).hostname, config.model)
        self._config = config
        self._opener = build_opener(NoRedirect)

    def request(self, phase, messages, payload, max_tokens):
        config = self._config
        endpoint = config.base_url if config.base_url.endswith("/chat/completions") else config.base_url + "/chat/completions"
        options = {"model": config.model, "messages": messages, "temperature": 0,
                   "max_tokens": max_tokens, "response_format": {"type": "json_object"}}
        if self.provider == "api.deepseek.com":
            options["thinking"] = {"type": "disabled"}
        body = json.dumps(options).encode()
        request = Request(endpoint, data=body, headers={"Authorization": f"Bearer {config.api_key}",
                                                       "Content-Type": "application/json"}, method="POST")
        try:
            with self._opener.open(request, timeout=config.timeout_seconds) as response:
                content = response.read(MAX_RESPONSE_BYTES + 1)
        except HTTPError as error:
            error.close()
            raise LLMError(f"Provider returned HTTP {error.code}") from None
        except (URLError, OSError) as error:
            reason = type(error.reason).__name__ if isinstance(error, URLError) else type(error).__name__
            raise LLMError(f"Transport failed ({reason})") from None
        if len(content) > MAX_RESPONSE_BYTES:
            raise InvalidOutput("provider response exceeds size limit")
        try:
            response = json.loads(content)
            message = response["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError, ValueError) as error:
            raise InvalidOutput("provider returned no usable JSON message") from error
        if not isinstance(message, str) or not message.strip() or config.api_key in message:
            raise InvalidOutput("provider returned empty or sensitive content")
        usage = response.get("usage") or {}
        usage = {key: value for key, value in usage.items()
                 if key in {"prompt_tokens", "completion_tokens", "total_tokens"} and type(value) is int} if isinstance(usage, dict) else {}
        actual = response.get("model")
        actual = actual if isinstance(actual, str) and len(actual) <= 160 and config.api_key not in actual else config.model
        return message, actual, usage


class MockClient(BaseClient):
    def __init__(self, fixture=None):
        super().__init__("mock", "fixture", "gfp-mock-v1")
        self.fixture = fixture

    def request(self, phase, messages, payload, max_tokens):
        if self.fixture:
            result = self.fixture(phase, payload)
        elif phase == "hypotheses":
            result = mock_hypotheses(payload)
        else:
            result = {"reviews": [{
                "experiment_variant_id": row["experiment_variant_id"],
                "scientific_rationale": ("Ridge ranked the candidate within the fallback pool."
                                         if row["selection_source"] == "fallback" else
                                         "The candidate satisfies the recorded search rule and ranks highly by Ridge."),
                "supporting_evidence": row["allowed_evidence"][:3],
                "potential_risks": "Effects may depend on the unmeasured substitution background.",
                "limitations": "The score is a model estimate. Candidate fluorescence has not been measured here.",
            } for row in payload["recommendations"]]}
            if "knowledge" in payload:
                for review in result["reviews"]:
                    allowed = payload["knowledge"]["allowed_by_candidate"][review["experiment_variant_id"]]
                    review.update(knowledge_evidence_ids=allowed[:2], applied_rule_ids=["K10"],
                                  knowledge_based_risks="Possible property effects remain untested.")
        return (result if isinstance(result, str) else json.dumps(result)), self.model, {}


def mock_hypotheses(payload):
    evidence = payload["evidence"]
    assoc = evidence["associations"]
    supported = [row for row in assoc if not row["matched_low_support"]]
    choices = []
    positions = set()
    for row in supported or assoc:
        if row["position"] not in positions:
            choices.append(row)
            positions.add(row["position"])
        if len(choices) == 4:
            break
    result = []

    def add(strategy, params, refs, statement, exploratory=False):
        result.append({
            "hypothesis_id": f"H{len(result) + 1}", "hypothesis": statement, "strategy": strategy,
            "strategy_parameters": params, "supporting_evidence": refs, "exploratory": exploratory,
            "expected_outcome": "Identify candidates with predicted high GFP fluorescence.",
            "limitations": "Observed associations may depend on background. Candidate fluorescence is unknown.",
        })

    if choices:
        add("combine_substitutions", {"preferred_substitutions": [r["substitution"] for r in choices],
                                      "min_required_matches": min(2, len(choices))},
            [r["evidence_id"] for r in choices], "Combine substitutions with favorable observed associations.",
            not bool(supported))
    parents = evidence["top"][:2]
    if parents:
        add("local_parent_optimization", {"parent_variant_ids": [r["experiment_variant_id"] for r in parents],
                                           "max_hamming_distance": 2},
            [r["evidence_id"] for r in parents], "Explore a small Hamming neighborhood of high measured variants.")
    sites = choices[:3]
    if sites:
        add("site_focused_exploration", {"target_positions": [r["position"] for r in sites],
                                        "min_required_matches": 1},
            [r["evidence_id"] for r in sites], "Explore observed sites in alternate substitution backgrounds.",
            not bool(supported))
    if "knowledge" in payload:
        for item in result:
            strategy = item["strategy"]
            rule = "K06" if strategy == "local_parent_optimization" else "K10"
            if strategy != "local_parent_optimization" and set(
                    item["strategy_parameters"].get("preferred_substitutions", [])
            ).intersection(payload["knowledge"]["positive_matched_substitutions"]):
                rule = "K02"
            item.update(knowledge_evidence_ids=[f"rule:{rule}"], applied_rule_ids=[rule],
                        biological_rationale="The fixture uses a supplied rule when choosing the search parameters.",
                        knowledge_based_risks="Property and matched-history evidence are contextual.")
    if "recent_experimental_feedback" in payload:
        for item in result:
            item.update(previous_hypothesis_id=None, decision="new", decision_evidence_ids=[],
                        decision_reason="The deterministic fixture proposes a search from the updated history.",
                        remaining_uncertainty="Unmeasured variant fitness remains unknown.")
    return {"hypotheses": result}
