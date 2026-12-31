"""Two interchangeable ways to answer a prompt: the Claude API or an offline replay."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import anthropic

from schema import Extraction

# USD per 1M tokens (input, output), Anthropic list prices as of December 2026.
PRICES = {
    "claude-opus-5-6": (4.00, 20.00),
    "claude-sonnet-5-6": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
}
DEFAULT_MODEL = "claude-opus-5-6"


class ProviderError(Exception):
    """The provider is unavailable even after its own retries."""


@dataclass
class Completion:
    text: str
    stop_reason: str
    input_tokens: int
    output_tokens: int


class Provider(Protocol):
    name: str
    model: str

    def complete(self, note_id: str, system: str, user: str) -> Completion: ...


class AnthropicProvider:
    name = "anthropic"

    def __init__(self, model: str = DEFAULT_MODEL, client: anthropic.Anthropic | None = None):
        self.model = model
        self.client = client or anthropic.Anthropic(timeout=60.0)  # retries 429/5xx/network twice

    def complete(self, note_id: str, system: str, user: str) -> Completion:
        try:
            response = self.client.messages.create(
                model=self.model,
                max_tokens=16000,
                system=system,
                messages=[{"role": "user", "content": user}],
                output_config={
                    "effort": "medium",
                    "format": {"type": "json_schema", "schema": anthropic.transform_schema(Extraction)},
                },
            )
        # A wrong key or a bad request is a setup bug, so those still crash loudly.
        except (anthropic.RateLimitError, anthropic.InternalServerError, anthropic.APIConnectionError) as error:
            raise ProviderError(f"{type(error).__name__}: {error}") from error

        text = "".join(block.text for block in response.content if block.type == "text")
        usage = response.usage
        return Completion(text, response.stop_reason, usage.input_tokens, usage.output_tokens)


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
        return Completion(text, "end_turn", len(system + user) // 3, len(text) // 3)
