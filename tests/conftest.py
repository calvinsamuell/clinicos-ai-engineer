import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))


@pytest.fixture
def notes():
    return {n["id"]: n["text"] for n in json.loads((ROOT / "data/clinical_notes.json").read_text(encoding="utf-8"))}


@pytest.fixture
def good():
    """The accepted mock answer per note, as plain dicts that a test can damage."""
    answers = json.loads((ROOT / "fixtures/mock_responses.json").read_text(encoding="utf-8"))
    return {note_id: replies[-1] for note_id, replies in answers.items()}
