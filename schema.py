"""The strict output contract. Anything that does not fit this is rejected."""

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

DOSE = re.compile(r"\d+([.,]\d+)?\s*(mg|g|µg|mcg|ml|IE|Tbl\.?|Tabletten?|Tropfen)", re.IGNORECASE)


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class Medication(StrictModel):
    name: str = Field(min_length=1)
    dose: str | None
    status: Literal["active", "stopped", "prescribed", "uncertain"]

    @field_validator("dose")
    @classmethod
    def dose_needs_number_and_unit(cls, dose: str | None) -> str | None:
        if dose is not None and not DOSE.fullmatch(dose):
            raise ValueError(f"dose {dose!r} is not '<number> <unit>'; use null and add an uncertainty flag")
        return dose


class Extraction(StrictModel):
    symptoms: list[str]
    medications: list[Medication]
    allergies_or_warnings: list[str]
    follow_up_actions: list[str]
    uncertainty_flags: list[str]

    @model_validator(mode="after")
    def unclear_medication_must_be_flagged(self) -> "Extraction":
        flags = " ".join(self.uncertainty_flags).lower()
        for med in self.medications:
            unclear = med.dose is None or med.status == "uncertain"
            if unclear and med.name.lower() not in flags:
                raise ValueError(f"{med.name!r} has a null dose or uncertain status but no uncertainty flag names it")
        return self
