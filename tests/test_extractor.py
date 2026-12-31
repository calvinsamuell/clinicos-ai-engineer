"""Retry, fallback and the real Anthropic adapter (against a fake HTTP server)."""

import json

import anthropic
import httpx2
import pytest

from extractor import MAX_ATTEMPTS, extract
from providers import AnthropicProvider, Completion, ProviderError


class Scripted:
    name, model = "scripted", "claude-opus-5-6"

    def __init__(self, *steps):
        self.steps, self.prompts = list(steps), []

    def complete(self, note_id, system, user):
        self.prompts.append(user)
        step = self.steps.pop(0)
        if isinstance(step, Exception):
            raise step
        text, stop_reason = step
        return Completion(text, stop_reason, 1000, 100)


def test_retry_tells_the_model_what_was_wrong(good, notes):
    bad = json.dumps(good["note_05"]).replace("Metf...", "Metformin")
    provider = Scripted((bad, "end_turn"), (json.dumps(good["note_05"]), "end_turn"))
    result, log = extract("note_05", notes["note_05"], provider)
    assert result.medications[0].name == "Metf..."
    assert "'Metformin' is not written in the note" in provider.prompts[1]
    assert (log.attempts, log.fallback) == (2, False)
    assert log.est_cost_usd == pytest.approx((2000 * 4 + 200 * 20) / 1e6)  # both attempts are billed


@pytest.mark.parametrize(
    ("steps", "attempts"),
    [
        ([("not json", "end_turn")] * MAX_ATTEMPTS, MAX_ATTEMPTS),
        ([("", "max_tokens")] * MAX_ATTEMPTS, MAX_ATTEMPTS),
        ([("", "refusal")], 1),
        ([ProviderError("down")], 1),
    ],
)
def test_falls_back_to_manual_review(steps, attempts, notes):
    result, log = extract("note_01", notes["note_01"], Scripted(*steps))
    assert log.fallback and log.attempts == attempts
    assert result.medications == [] and "manuell" in result.uncertainty_flags[0]


def fake_api(handler):
    http = anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(handler))
    return AnthropicProvider(client=anthropic.Anthropic(api_key="test", http_client=http, max_retries=0))


def test_anthropic_adapter_request_and_response(good, notes):
    sent = {}

    def handler(request):
        sent.update(json.loads(request.content))
        return httpx2.Response(200, json={
            "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-opus-5-6",
            "content": [
                {"type": "thinking", "thinking": "", "signature": "x"},
                {"type": "text", "text": json.dumps(good["note_01"])},
            ],
            "stop_reason": "end_turn", "stop_sequence": None,
            "usage": {"input_tokens": 700, "output_tokens": 300},
        })

    result, log = extract("note_01", notes["note_01"], fake_api(handler))
    assert result.medications[0].dose == "400mg"
    assert (log.input_tokens, log.output_tokens) == (700, 300)
    assert sent["output_config"]["format"]["schema"]["additionalProperties"] is False
    assert notes["note_01"] in sent["messages"][0]["content"]


def error(status):
    return lambda request: httpx2.Response(status, json={"type": "error", "error": {"type": "x", "message": "x"}})


def test_outage_falls_back_but_bad_key_crashes(notes):
    assert extract("note_01", notes["note_01"], fake_api(error(529)))[1].fallback
    with pytest.raises(anthropic.AuthenticationError):
        extract("note_01", notes["note_01"], fake_api(error(401)))
