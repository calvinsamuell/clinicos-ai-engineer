# Clinical note extraction (ClinicOS AI Engineer exercise)

Turns 5 synthetic German clinical notes into strict JSON. Values the note does not support are rejected, and unclear ones are flagged for a doctor.

## Run it

Needs Python 3.10+. No API key required.

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python run.py
```

This extracts all notes, logs latency, tokens and cost per note, and runs the evaluation. Results are saved to `out/`.

```bash
.venv/bin/python -m pytest -q                     # tests
.venv/bin/python run.py --provider gemini         # live Gemini API, needs GEMINI_API_KEY
.venv/bin/python evaluate.py                      # re-score the last run
.venv/bin/python evaluate.py results/gemini-helium   # score the saved live run
```

The live run uses `gemini-helium`, which has a free tier (20 requests per day when I tested). Google may use free-tier input to improve its products, so only send synthetic notes. The logged cost uses paid-tier prices.

## How it works

```
note -> prompt -> model -> schema check -> grounding check -> result
                    ^            |               |
                    +-- retry with the problems -+   after 3 attempts: empty result + "manual review" flag
```

| File | Job |
|---|---|
| `schema.py` | Pydantic contract. Unknown fields fail, a dose needs a number and a unit, and an unclear medication must be named in a flag. |
| `grounding.py` | Plain code, no LLM. Drug names, numbers and symptoms must occur in the note, and a dose must stand next to its own drug. |
| `extractor.py` | The retry and fallback loop, plus the latency and cost log. |
| `providers.py` | Gemini API or offline replay, behind the same interface. |
| `evaluate.py` | 9 checks per note against `fixtures/expected.json`. |

## What the results mean

The default run **replays hand-written answers** from `fixtures/mock_responses.json`. Two of them are wrong on purpose: `note_02` starts with cut-off JSON, and `note_05` first claims "Metformin 1000mg". Everything after the model call is the real code.

So 45/45 in this mode shows that the pipeline and the eval work. It says nothing about model accuracy. Mock tokens and cost are estimates without thinking tokens, and mock latency is only local processing time.

### Live runs with `gemini-helium`

| Setup | Checks passed |
|---|---|
| Thinking `medium`, first prompt | 45/45 |
| Thinking `medium`, final prompt (saved in `results/gemini-helium/`) | 45/45 |
| Thinking `low`, final prompt, two runs | 45/45 and 43/45 |

Two more `medium` runs hit the daily free limit. The 2 notes that finished passed all checks, and the rest fell back to manual review as intended.

- **Why `medium`:** one `low` run dropped the planned pause in `note_05` and the unclear medication in `note_03`. `medium` cost about $0.04 per run at paid prices, against $0.02 for `low`.
- **One prompt change:** the first prompt also flagged harmless phrases such as "seit 3 Tagen". The final one only flags appointments without a full date.
- **Latency was high:** 13 to 26 seconds per note in the saved run, on the free tier. Lower thinking did not clearly help.
- **What this does not show:** no live answer was rejected, so only the replay exercises the retry. Five notes that I also used to adjust the prompt are a smoke test, not an accuracy measurement.

## Not for real patients as it stands

This setup is fine for synthetic notes only. The [Gemini API terms](https://ai.google.dev/gemini-api/terms) exclude use in clinical practice, require paid services for apps offered to users in the EEA, and forbid sending sensitive data to the free tier. A real product needs a provider and a contract that cover medical use and patient data. `providers.py` is the only file that calls the model API, so a swap stays small. The run log can also quote parts of a note and would need redaction.

## Judgment calls to confirm with a clinician

- **HCT in `note_02` is `uncertain`, not `prescribed`.** The change was only "besprochen"; no prescription is documented.
- **"Metf..." in `note_05` stays as written.** It is probably metformin, but completing the name would be a guess.
- **Some facts have no field in the schema:** Hypertonie, blood pressure, Zystitis, Nitrit, and intake schedules such as "1-0-0". I left them out instead of calling them symptoms, and would propose `diagnoses`, `findings` and `schedule`.

## Decision Log

1. **Built first:** the schema and the grounding check, because a well-formed but invented dose is the most dangerous error here.
2. **Biggest tradeoff:** if a note still fails after 3 attempts, the whole result is dropped for manual review. That loses good fields but never shows a half-trusted record.
3. **Second tradeoff:** the default run is an offline replay, so anyone can run it without a key. The saved live run covers what the replay cannot show.
4. **Where AI helped:** Claude Code wrote most of the code, the fixtures and the tests that damage good answers to prove the checks fail when they should.
5. **Where AI fell short:** it wrote both the mock answers and the expected values, so they agree by design. The live runs are the first real test, and the expected values still need a clinician's review.
6. **With another day:** compare several models on a larger labelled set, repeat each run to measure stability, keep the valid fields when only one fails, and add the missing schema fields.
