"""Score saved extractions against hand-written expectations. Exit code 1 if any check fails.

The expected values come from reading the notes, not from the pipeline, so a
result that passed the pipeline's own guardrails can still fail here.
"""

import json
import re
import sys
from pathlib import Path

from pydantic import ValidationError

from grounding import normalize
from schema import Extraction

ROOT = Path(__file__).parent


def load(path: str):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def field_text(output: dict, field: str) -> str:
    return normalize(json.dumps(output[field], ensure_ascii=False))


def evaluate_note(note: str, output: dict, log: dict, expected: dict) -> dict[str, bool]:
    checks = {"schema_valid": True, "not_fallback": not log["fallback"]}
    try:
        Extraction.model_validate(output)
    except ValidationError:
        return checks | {"schema_valid": False}  # the other checks need a valid shape

    # "Metf" and "Metf..." are the same illegible name.
    want = {name.rstrip("."): value for name, value in expected["medications"].items()}
    got = {m["name"].rstrip("."): m for m in output["medications"]}
    same_drugs = set(got) == set(want) and len(output["medications"]) == len(want)
    checks["medications_complete"] = same_drugs
    checks["dose_correct"] = same_drugs and all(
        (got[n]["dose"] or "").replace(" ", "") == (dose or "") for n, (dose, _) in want.items()
    )
    checks["status_correct"] = same_drugs and all(got[n]["status"] == status for n, (_, status) in want.items())

    digits = lambda text: set(re.findall(r"\d+", text))
    checks["no_invented_numbers"] = digits(json.dumps(output, ensure_ascii=False)) <= digits(note)
    checks["no_forbidden_terms"] = not any(
        term in field_text(output, field) for field, terms in expected["must_not_mention"].items() for term in terms
    )

    # Each inner list holds alternatives; one of them has to appear.
    def mentions(field: str) -> bool:
        return all(
            any(normalize(option) in field_text(output, field) for option in options)
            for options in expected["must_mention"].get(field, [])
        )

    checks["uncertainty_surfaced"] = mentions("uncertainty_flags")
    checks["key_facts_found"] = all(map(mentions, ("symptoms", "allergies_or_warnings", "follow_up_actions")))
    return checks


def main(folder: str = "out") -> int:
    notes = {n["id"]: n["text"] for n in load("data/clinical_notes.json")}
    expected, outputs = load("fixtures/expected.json"), load(f"{folder}/extractions.json")
    logs = {log["note_id"]: log for log in load(f"{folder}/run_log.json")}

    scores = {i: evaluate_note(notes[i], outputs[i], logs[i], expected[i]) for i in notes}
    names = list(dict.fromkeys(name for checks in scores.values() for name in checks))

    print("\nEVALUATION" + " " * 14 + "  ".join(scores))
    for name in names:
        marks = [{True: "pass", False: "FAIL", None: "skip"}[checks.get(name)] for checks in scores.values()]
        print(f"  {name:<22}" + "  ".join(f"{mark:<7}" for mark in marks))

    results = [ok for checks in scores.values() for ok in checks.values()]
    print(f"\n{sum(results)}/{len(names) * len(scores)} checks passed")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:2]))
