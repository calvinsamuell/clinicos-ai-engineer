"""Retry, fallback and the real Gemini adapter (against a fake HTTP server)."""

import json

import httpx2
import pytest
from google import genai
from google.genai import errors, types

from extractor import MAX_ATTEMPTS, extract
from providers import GeminiProvider, Completion, ProviderError


class Scripted:
    name, model = "scripted", "gemini-helium"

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
    provider = Scripted((bad, "STOP"), (json.dumps(good["note_05"]), "STOP"))
    result, log = extract("note_05", notes["note_05"], provider)
    assert result.medications[0].name == "Metf..."
    assert "'Metformin' is not written in the note" in provider.prompts[1]
    assert (log.attempts, log.fallback) == (2, False)
    assert log.est_cost_usd == pytest.approx((2000 * 1.5 + 200 * 7.5) / 1e6)  # both attempts are billed


@pytest.mark.parametrize(
    ("steps", "attempts"),
    [
        ([("not json", "STOP")] * MAX_ATTEMPTS, MAX_ATTEMPTS),
        ([("", "MAX_TOKENS")] * MAX_ATTEMPTS, MAX_ATTEMPTS),
        ([ProviderError("down")], 1),
    ],
)
def test_falls_back_to_manual_review(steps, attempts, notes):
    result, log = extract("note_01", notes["note_01"], Scripted(*steps))
    assert log.fallback and log.attempts == attempts
    assert result.medications == [] and "manuell" in result.uncertainty_flags[0]


def fake_api(handler):
    http = httpx2.Client(transport=httpx2.MockTransport(handler))
    return GeminiProvider(client=genai.Client(api_key="test", http_options=types.HttpOptions(httpx_client=http)))


def test_gemini_adapter_request_and_response(good, notes):
    sent = {}

    def handler(request):
        sent.update(json.loads(request.content))
        return httpx2.Response(200, json={
            "candidates": [{
                "content": {"role": "model", "parts": [{"text": json.dumps(good["note_01"])}]},
                "finishReason": "STOP",
            }],
            "usageMetadata": {"promptTokenCount": 700, "candidatesTokenCount": 200, "thoughtsTokenCount": 100},
        })

    result, log = extract("note_01", notes["note_01"], fake_api(handler))
    assert result.medications[0].dose == "400mg"
    assert (log.input_tokens, log.output_tokens) == (700, 300)  # thinking tokens count as output
    assert sent["generationConfig"]["responseJsonSchema"]["additionalProperties"] is False
    assert notes["note_01"] in sent["contents"][0]["parts"][0]["text"]


def test_blocked_prompt_falls_back(notes):
    blocked = {"promptFeedback": {"blockReason": "OTHER"}, "usageMetadata": {"promptTokenCount": 700}}
    _, log = extract("note_01", notes["note_01"], fake_api(lambda request: httpx2.Response(200, json=blocked)))
    assert log.fallback and "BLOCKED" in log.problems[0]


def error(status):
    return lambda request: httpx2.Response(status, json={"error": {"code": status, "message": "x", "status": "X"}})


def test_outage_falls_back_but_bad_key_crashes(notes):
    for status in (429, 503):
        assert extract("note_01", notes["note_01"], fake_api(error(status)))[1].fallback
    with pytest.raises(errors.ClientError):
        extract("note_01", notes["note_01"], fake_api(error(400)))
