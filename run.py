"""Extract all notes, log latency and cost, then run the evaluation."""

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import evaluate
from extractor import extract
from providers import DEFAULT_MODEL, PRICES, AnthropicProvider, MockProvider

ROOT = Path(__file__).parent


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=["mock", "anthropic"], default="mock")
    parser.add_argument("--model", choices=PRICES, default=DEFAULT_MODEL)
    args = parser.parse_args()
    provider = {"mock": MockProvider, "anthropic": AnthropicProvider}[args.provider](args.model)

    notes = json.loads((ROOT / "data/clinical_notes.json").read_text(encoding="utf-8"))
    outputs, logs = {}, []

    note_text = "offline replay, tokens and cost are estimates" if args.provider == "mock" else "live API"
    print(f"RUN  provider={args.provider}  model={args.model}  ({note_text})")
    for note in notes:
        result, log = extract(note["id"], note["text"], provider)
        outputs[note["id"]] = result.model_dump()
        logs.append(asdict(log))
        print(
            f"  {log.note_id}  attempts={log.attempts}  fallback={log.fallback}  {log.latency_ms:>8.1f} ms  "
            f"tokens={log.input_tokens}/{log.output_tokens}  ~${log.est_cost_usd:.5f}"
        )
        for problem in log.problems:
            print(f"           rejected: {problem}")
    print(f"  total ~${sum(log['est_cost_usd'] for log in logs):.5f}")

    out = ROOT / "out"
    out.mkdir(exist_ok=True)
    (out / "extractions.json").write_text(json.dumps(outputs, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "run_log.json").write_text(json.dumps(logs, ensure_ascii=False, indent=2), encoding="utf-8")
    return evaluate.main()


if __name__ == "__main__":
    sys.exit(main())
