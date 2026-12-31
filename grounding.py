"""Deterministic check that extracted values really occur in the note.

A schema only proves the shape is right. This catches values that are
well-formed but invented, such as a dose the note never states.
"""

import re

from schema import Extraction

# Words the model may add to connect terms taken from the note.
GLUE = {"unter", "wegen", "nicht", "ohne", "nach", "seit", "verdacht"}

# Share of an item's words that must come from the note. Follow-ups are looser
# because they are often rephrased ("Termin zur Nachsorge" -> "Nachsorgetermin").
MIN_GROUNDED = {"symptoms": 1.0, "allergies_or_warnings": 1.0, "follow_up_actions": 0.5}


def normalize(text: str) -> str:
    """Lowercase and make ö / oe / o equal, since the notes mix all three."""
    text = text.lower().replace("ß", "ss").translate(str.maketrans("äöü", "aou"))
    return text.replace("ae", "a").replace("oe", "o").replace("ue", "u")


def numbers(text: str) -> set[str]:
    return {n.replace(",", ".") for n in re.findall(r"\d+(?:[.,]\d+)*", text)}


def grounded_share(item: str, note: str) -> float:
    words = [w for w in re.findall(r"[^\W\d_]{4,}", normalize(item)) if w not in GLUE]
    # Cut the last two letters so German endings match (trockener / trockenen).
    hits = [w[: max(4, len(w) - 2)] in normalize(note) for w in words]
    return sum(hits) / len(hits) if hits else 1.0


def dose_follows_name(name: str, dose: str, note: str) -> bool:
    """The dose must stand right after this drug's name, not just anywhere in the note."""
    name, dose, note = (re.sub(r"\s", "", normalize(s)) for s in (name, dose, note))
    return re.search(re.escape(name) + r"\D{0,15}" + re.escape(dose) + r"(?!\w*\?)", note) is not None


def find_ungrounded(result: Extraction, note: str) -> list[str]:
    """Return one readable problem per invented value; an empty list means all clear."""
    problems = []
    for med in result.medications:
        if normalize(med.name) not in normalize(note):
            problems.append(f"medication name {med.name!r} is not written in the note")
        elif med.dose and not dose_follows_name(med.name, med.dose, note):
            problems.append(f"dose {med.dose!r} is not stated for {med.name!r} in the note")

    for field, minimum in MIN_GROUNDED.items():
        for item in getattr(result, field):
            if grounded_share(item, note) < minimum:
                problems.append(f"{field}: {item!r} uses terms that are not in the note")

    for field in (*MIN_GROUNDED, "uncertainty_flags"):
        for item in getattr(result, field):
            if invented := numbers(item) - numbers(note):
                problems.append(f"{field}: {item!r} contains numbers not in the note: {sorted(invented)}")
    return problems
