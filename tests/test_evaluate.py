"""An eval that cannot fail is worthless, so check that each kind of error turns a check red."""

import pytest

from evaluate import evaluate_note, load


def damage(output, field, value):
    output["medications"][0][field] = value


@pytest.mark.parametrize(
    ("note_id", "change", "check"),
    [
        ("note_01", lambda o: o.pop("symptoms"), "schema_valid"),
        ("note_02", lambda o: o["medications"].pop(), "medications_complete"),
        ("note_01", lambda o: damage(o, "dose", "600mg"), "dose_correct"),
        ("note_04", lambda o: damage(o, "status", "active"), "status_correct"),
        ("note_01", lambda o: o["follow_up_actions"].append("Kontrolle in 14 Tagen"), "no_invented_numbers"),
        ("note_01", lambda o: o["symptoms"].append("Fieber"), "no_forbidden_terms"),
        ("note_03", lambda o: o["uncertainty_flags"].clear(), "uncertainty_surfaced"),
        ("note_04", lambda o: o["allergies_or_warnings"].clear(), "key_facts_found"),
    ],
)
def test_eval_catches(note_id, change, check, good, notes):
    expected = load("fixtures/expected.json")[note_id]
    log = {"fallback": False}
    assert all(evaluate_note(notes[note_id], good[note_id], log, expected).values())
    change(good[note_id])
    assert evaluate_note(notes[note_id], good[note_id], log, expected)[check] is False
