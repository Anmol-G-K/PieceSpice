# Security policy

## Supported versions

| Version | Supported |
|---|---|
| `0.2.x` (pre-release) | Yes — fixes land on `main` |
| `0.1.x` | No — superseded |

Pre-releases receive fixes but no backports: there is one supported line at a
time, and it is the newest.

## Reporting a vulnerability

**Do not open a public issue.** Use GitHub's private vulnerability reporting
("Report a vulnerability" under the Security tab), or contact the maintainer
directly through the address on the repository profile.

Please include the affected version or commit, what an attacker can do with it,
and the smallest reproduction you can manage. You will get an acknowledgement
and an assessment of severity; disclosure is coordinated with you.

## Scope — what this project can and cannot do

This is a modelling framework, and the honest threat model is narrow:

- **Not in scope:** LTspice, the vendor `.lib` files under `SpiceModels/`, and
  third-party packages. Report those to their authors.
- **In scope:** the Python package — parsing untrusted netlist and library text,
  the custom solver's parser and envelope, the CSV/JSON readers that consume
  records, and the CLI's handling of paths.

The parsers accept text from outside this repository by design, so
denial-of-service through pathological input (a netlist that makes the parser or
the solver consume unbounded memory or time) **is** a valid report.

## What is not a vulnerability

- A wrong number. That is a fidelity defect: open an ordinary issue with the
  record path.
- A model or bench that declines to run and reports `UnsupportedConstruct` or
  `not_measured`. The solver is designed to fail closed and route to the external
  engine; refusing is the intended behaviour, not a bypass.
