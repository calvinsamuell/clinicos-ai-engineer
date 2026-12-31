"""One note in, one valid Extraction out: call, validate, retry with feedback, fall back."""

import time
from dataclasses import dataclass, field

from pydantic import ValidationError

from grounding import find_ungrounded
from prompt import SYSTEM, user_prompt
from providers import PRICES, Provider, ProviderError
from schema import Extraction

MAX_ATTEMPTS = 3


@dataclass
class RunLog:
    note_id: str
    provider: str
    model: str
    attempts: int = 0
    fallback: bool = False
    latency_ms: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    est_cost_usd: float = 0.0
    problems: list[str] = field(default_factory=list)


def check(text: str, note: str) -> tuple[Extraction | None, list[str]]:
    """Validate the shape first, then the content."""
    try:
        result = Extraction.model_validate_json(text)
    except ValidationError as error:
        return None, [f"{'.'.join(map(str, e['loc'])) or 'output'}: {e['msg']}" for e in error.errors()]
    return result, find_ungrounded(result, note)


def manual_review() -> Extraction:
    """The safe answer when nothing trustworthy came back: no data, one clear flag."""
    return Extraction(
        symptoms=[],
        medications=[],
        allergies_or_warnings=[],
        follow_up_actions=[],
        uncertainty_flags=["Automatische Extraktion fehlgeschlagen: Notiz muss manuell geprüft werden."],
    )


def extract(note_id: str, note: str, provider: Provider) -> tuple[Extraction, RunLog]:
    log = RunLog(note_id, provider.name, provider.model)
    result, previous, problems = None, None, []
    start = time.perf_counter()

    while log.attempts < MAX_ATTEMPTS:
        log.attempts += 1
        try:
            answer = provider.complete(note_id, SYSTEM, user_prompt(note, previous, problems))
        except ProviderError as error:
            log.problems.append(str(error))
            break  # the SDK already retried
        log.input_tokens += answer.input_tokens
        log.output_tokens += answer.output_tokens

        if answer.stop_reason == "refusal":
            log.problems.append("model refused")
            break
        if answer.stop_reason != "end_turn":  # cut off, or schema not enforced: ask again from scratch
            log.problems.append(f"unusable answer: {answer.stop_reason}")
            previous, problems = None, []
            continue

        candidate, problems = check(answer.text, note)
        if not problems:
            result = candidate
            break
        previous = answer.text
        log.problems.extend(problems)

    if result is None:
        log.fallback = True
        result = manual_review()

    price_in, price_out = PRICES[provider.model]
    log.est_cost_usd = round((log.input_tokens * price_in + log.output_tokens * price_out) / 1_000_000, 6)
    log.latency_ms = round((time.perf_counter() - start) * 1000, 1)
    return result, log
