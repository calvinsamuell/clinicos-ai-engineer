"""Damage a good answer in one way and make sure the guardrails notice."""

import json

import pytest

from extractor import check
from grounding import dose_follows_name


def problems_after(output, note):
    return check(json.dumps(output), note)[1]


@pytest.mark.parametrize("note_id", ["note_01", "note_02", "note_03", "note_04", "note_05"])
def test_good_answers_pass(note_id, good, notes):
    assert problems_after(good[note_id], notes[note_id]) == []


def test_rejects_extra_field_and_unknown_status(good, notes):
    good["note_01"]["diagnosis"] = "Bronchitis"
    good["note_01"]["medications"][0]["status"] = "paused"
    assert len(problems_after(good["note_01"], notes["note_01"])) == 2


@pytest.mark.parametrize("dose", ["1000", "1000?", "1000mg"])
def test_rejects_every_way_to_guess_the_illegible_dose(dose, good, notes):
    good["note_05"]["medications"][0]["dose"] = dose
    assert problems_after(good["note_05"], notes["note_05"])


def test_rejects_uncertain_medication_without_flag(good, notes):
    good["note_05"]["uncertainty_flags"] = ["Notiz unleserlich."]
    assert problems_after(good["note_05"], notes["note_05"])


def test_rejects_invented_symptom_and_action(good, notes):
    good["note_01"]["symptoms"].append("akute Bronchitis")
    good["note_01"]["follow_up_actions"].append("Thorax anfordern")
    assert len(problems_after(good["note_01"], notes["note_01"])) == 2


def test_dose_must_belong_to_the_drug(notes):
    note = notes["note_02"]
    assert dose_follows_name("HCT", "12.5 mg", note)
    assert not dose_follows_name("HCT", "5mg", note)  # also a substring of "12.5mg"
    assert not dose_follows_name("Amlodipin", "12.5mg", note)


def test_umlaut_spelling_does_not_matter(good, notes):
    good["note_02"]["symptoms"] = ["Knöchelödem"]  # the note says "Knochelodem"
    assert problems_after(good["note_02"], notes["note_02"]) == []
