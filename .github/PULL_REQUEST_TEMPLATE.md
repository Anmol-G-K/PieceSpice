## What changed

<!-- One paragraph. The change, not the plan step. -->

## Why

<!-- The measurement, defect or decision that motivates it. Link the record. -->

## Verification

<!-- Commands you actually ran, with their outcomes. -->

- [ ] `PIECESPICE_LIVE=0 uv run pytest -q` → 
- [ ] `uv run ruff check --select E9,F63,F7,F82 .` → 
- [ ] Live checks (if the change touches LTspice or a bench) →

## Checklist

- [ ] No metric without provenance — anything unmeasured is `not_measured` with a reason
- [ ] Any changed bar lives in `config/acceptance.yaml` with its label
- [ ] New or updated test for the changed behaviour
- [ ] Newest-first entry in `docs/development-log.md`
- [ ] `SpiceModels/` untouched
- [ ] Emitted models still ASCII
