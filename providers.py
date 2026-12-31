"""Two interchangeable ways to answer a prompt: the Gemini API or an offline replay."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import httpx2
from google import genai
from google.genai import errors, types

from schema import Extraction

# USD per 1M tokens (input, output), Google paid-tier list prices as of December 2026.
PRICES = {
    "gemini-helium": (1.50, 7.50),
    "gemini-4-carbon": (4.00, 20.00),
    "gemini-3.5-flash-lite": (0.30, 2.50),
}
DEFAULT_MODEL = "gemini-helium"


class ProviderError(Exception):
    """The provider is unavailable even after its own retries."""


@dataclass
class Completion:
    text: str
    stop_reason: str  # "STOP" means a complete answer
    input_tokens: int
    output_tokens: int


class Provider(Protocol):
    name: str
    model: str

    def complete(self, note_id: str, system: str, user: str) -> Completion: ...


class GeminiProvider:
    name = "gemini"

    def __init__(self, model: str = DEFAULT_MODEL, client: genai.Client | None = None):
        self.model = model
        # The SDK only retries (429, 5xx, network) when retry_options is set. Timeout is in ms.
        options = types.HttpOptions(timeout=60_000, retry_options=types.HttpRetryOptions(attempts=3))
        self.client = client or genai.Client(http_options=options)  # reads GEMINI_API_KEY

    def complete(self, note_id: str, system: str, user: str) -> Completion:
        try:
            response = self.client.models.generate_content(
                model=self.model,
                contents=user,
                config=types.GenerateContentConfig(
                    system_instruction=system,
                    response_mime_type="application/json",
                    response_json_schema=Extraction.model_json_schema(),
                    thinking_config=types.ThinkingConfig(thinking_level=types.ThinkingLevel.MEDIUM),
                ),
            )
        except errors.ClientError as error:
            if error.code != 429:  # a wrong key or a bad request is a setup bug, so crash loudly
                raise
            raise ProviderError(f"rate limited: {str(error.message).partition(chr(10))[0]}") from error
        except (errors.ServerError, httpx2.TransportError) as error:
            raise ProviderError(f"{type(error).__name__}: {error}") from error

        usage = response.usage_metadata
        # Thinking tokens are billed as output but counted separately.
        output_tokens = (usage.candidates_token_count or 0) + (usage.thoughts_token_count or 0)
        input_tokens = usage.prompt_token_count or 0
        if not response.candidates:  # the prompt itself was blocked
            return Completion("", "BLOCKED", input_tokens, output_tokens)
        reason = response.candidates[0].finish_reason
        return Completion(response.text or "", reason.name if reason else "UNKNOWN", input_tokens, output_tokens)


class MockProvider:
    """Replays hand-written answers, including two bad first answers, to exercise the real pipeline."""

    name = "mock"

    def __init__(self, model: str = DEFAULT_MODEL, path: Path = Path(__file__).parent / "fixtures/mock_responses.json"):
        self.model = model  # only used to price the estimated tokens
        self.answers = json.loads(path.read_text(encoding="utf-8"))

    def complete(self, note_id: str, system: str, user: str) -> Completion:
        answers = self.answers[note_id]
        answer = answers.pop(0) if len(answers) > 1 else answers[0]
        text = answer if isinstance(answer, str) else json.dumps(answer, ensure_ascii=False)
        # Rough estimate: 3 characters per token for German text. Thinking tokens are not included.
        return Completion(text, "STOP", len(system + user) // 3, len(text) // 3)
