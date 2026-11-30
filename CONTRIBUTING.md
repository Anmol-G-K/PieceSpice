# Contributing

Thanks for looking. This repository is a research-grade framework, so the rules
below are less about process and more about keeping every number traceable.

## Getting set up

```bash
uv sync                                   # never pip install
uv run python -m cli.main doctor          # checks LTspice 26 and the environment
PIECESPICE_LIVE=0 uv run pytest -q        # offline suite
```

LTspice 26 is a system dependency on Windows. Anything that needs a live
simulation must be gated on `PIECESPICE_LIVE`; CI runs without LTspice and
without secrets.

## Before you open a pull request

1. `PIECESPICE_LIVE=0 uv run pytest -q` passes.
2. `uv run ruff check --select E9,F63,F7,F82 .` is clean — CI fails on this.
3. You added a test for the behaviour you changed, or you explain why it cannot
   be tested.
4. `docs/development-log.md` has a newest-first entry describing the change.
5. If you changed a number that appears in a document, you changed the record it
   came from, not the document alone.

## What gets rejected

- A metric without provenance. Missing evidence is `not_measured` **with a
  measured reason**, never an estimate, an interpolation or a substituted arm.
- A comparison between two arms measured at different sampling resolution.
- A hardcoded threshold. Acceptance numbers live in `config/acceptance.yaml`
  and carry a `recorded_baseline` or `project_decision` label.
- Per-vendor special cases without a declared, recorded relaxation.
- Edits under `SpiceModels/` — that directory is read-only vendor input.

Read `AGENTS.md` for the full invariant list and `docs/measurement_contract.md`
for how every figure in this project is defined.

## Commit style

`type(scope): subject`, imperative mood, present tense, no trailing period.

Types: `feat`, `fix`, `docs`, `test`, `chore`, `refactor`, `perf`. Scopes are
module names (`bench`, `engine`, `figures`, `notebooks`, `docs`).

The subject describes the change, not the plan step. A body is welcome when the
*why* is not visible in the diff — a rejected alternative, a measurement that
changed the decision, a trap that was walked into.

## Branches

- `main` — released and release-candidate state. Every commit here is expected
  to pass CI.
- `dev` — integration branch for unreleased work. The README on `dev` says so;
  a green `dev` is not a claim about a release.

Open pull requests against `dev` unless you are fixing a release defect.

## Versioning and releases

This project uses **[Semantic Versioning 2.0.0](https://semver.org/)**:
`MAJOR.MINOR.PATCH`, plus a pre-release suffix while a version is still in
testing.

| Suffix | Meaning here |
|---|---|
| `-alpha.N` | Early testing. Features are present, some will change or break. Interfaces may move. |
| `-beta.N` | Feature-complete for that version. Behaviour may still change; results are provisional. |
| `-rc.N` | Release candidate. Only defect fixes. |

Rules we follow:

- **MAJOR** — an emitted model, record schema, or acceptance bar changes in a way
  that makes old results incomparable with new ones.
- **MINOR** — new capability, backwards compatible (a new tier, a new analysis,
  a new bench).
- **PATCH** — fixes that change no interface and no recorded schema.
- A pre-release is **ordered**: `0.2.0-alpha.1` < `0.2.0-beta.1` < `0.2.0-rc.1`
  < `0.2.0`. Never publish an `alpha` after a `beta` of the same version — bump
  the version instead.
- Pre-releases are marked as such on GitHub; they are not "latest".

Releases are cut from `main`:

```bash
git checkout main && git pull
git tag -a v0.2.0-alpha.1 -m "v0.2.0-alpha.1"
git push origin v0.2.0-alpha.1
```

Pushing a `v*` tag runs `.github/workflows/release.yml`, which repeats the static
checks and the offline suite, builds the sdist and wheel, and publishes the
GitHub release. **A tag that fails CI is not a release** — delete the tag, fix,
and re-tag.

## Reporting a defect

Open an issue with the vendor or fixture, the command you ran, the record path,
and the value you expected against the value you measured. If it is a numerical
disagreement, say which arms and which resolution you compared — several
"defects" in this project's history were two differently-sampled traces.

Security issues: see [SECURITY.md](SECURITY.md).

## Code of conduct

Participation is covered by [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).
