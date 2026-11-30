# Results

Every measured result this project produces, from the ROM tiers to the custom
engine. Each figure is a recorded value from a JSON artifact under `reports/`;
the record path is given beside the table so any number can be traced, and the
rules under which a number may be claimed are in
[`measurement_contract.md`](measurement_contract.md).

**How to read the verdicts.** A gate verdict is `ACCEPT` or `REJECT` against the
bar in `config/acceptance.yaml`. A bar labelled `recorded_baseline` is the
device's own recorded value plus a declared band — passing it means *no
regression*, not *good*. `N/A` always carries its reason.

---

## 1. Static fidelity — Tier-2 CPWL channel (closed)

Full-sweep relative RMSE, peak-normalised per curve, against the vendor golden
model in LTspice. Source: `reports/comparison/<vendor>/unified_validation.json`
→ `gates.G1_static`.

| Vendor | Mean rel-RMSE | Bar (recorded baseline) | Worst endpoint | Endpoint bar | Verdict |
|---|---:|---:|---:|---:|---|
| EPC2216 | 2.0394 % | 2.0394 % | 0.5589 % | 4.13 % | ACCEPT |
| CPM2-1200 | 3.4287 % | 3.4287 % | 1.4597 % | 4.13 % | ACCEPT |
| IRFS7730PBF | **7.1596 %** | 7.0683 % | 3.9605 % | 4.13 % | **REJECT** |
| CSD16412Q5A | 8.4935 % | 8.4935 % | 4.1273 % | 4.13 % | ACCEPT |

IRFS misses its own recorded baseline by **0.0913 pp**. The Tier-2 model form is
closed: cap, plateau, knee-fit and blend variants were ablated on all four
devices and none improved the remaining deviation, so this is a recorded
baseline, not an open tuning target.

## 2. UROM canonical basis (C0, Tier-2 channel/charge)

Source: `reports/comparison/<vendor>/unified_validation.json`.
`P` = pass, `F` = reject, `–` = diagnostic only (never scored).

| Vendor | G0 | G1 static | G2 deriv. | G3 DPT | G4 timing/energy | G5 speed | G6 charge | Overall |
|---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|---|
| EPC2216 | P | P | P | P | **F** | P | P | **reject** |
| CPM2-1200 | P | P | P | P | **F** | P | P | **reject** |
| CSD16412Q5A | P | P | P | P | **F** | P | P | **reject** |
| IRFS7730PBF | P | **F** | P | **F** | **F** | **F** | P | **reject** |

Fidelity accepts 3 of 4 (TI, EPC, CPM2); timing/energy rejects 4 of 4; speed
accepts 3 of 4. **Overall verdict: reject 4/4** — the independent G4 gate rejects
every row, so no row is accepted even where fidelity passes.

## 3. UROM keyed ANN basis (`--basis ann`)

Same deck, same sandbox; the channel is the positive-conductance C-inf ANN.
Source: `reports/comparison/<vendor>/unified_ann_trap-default.json`.

| Vendor | G0 | G1 static | G2 deriv. | G3 DPT | G4 timing/energy | G5 speed | G6 charge | Overall |
|---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|---|
| EPC2216 | P | P | P | P | **F** | P | P | **reject** |
| CPM2-1200 | P | P | P | P | **F** | P | P | **reject** |
| CSD16412Q5A | P | P | P | P | **F** | P | P | **reject** |
| IRFS7730PBF | P | P | P | P | **F** | **F** | P | **reject** |

**Fidelity 4/4** — the ANN channel fixes IRFS's static and DPT gates — but G4
still rejects all four and G5 still rejects IRFS. Overall **reject 4/4**.

## 4. DPT waveform fidelity (G3) — both bases

Golden-vs-ROM relative waveform RMSE on a common compare grid (7,000 points,
2.0003 ns), device current `I(Lload) − I(Dclamp)`. Bars: 10 % Vds / 5 % Id.

| Vendor | C0 Vds | C0 Id | C0 | ANN Vds | ANN Id | ANN |
|---|---:|---:|---:|---:|---:|---:|
| EPC2216 | 0.7123 % | 0.6482 % | ACCEPT | 0.1087 % | 0.0277 % | ACCEPT |
| CSD16412Q5A | 1.9838 % | 1.2592 % | ACCEPT | 1.4772 % | 1.2421 % | ACCEPT |
| CPM2-1200 | 2.8933 % | 3.2086 % | ACCEPT | 0.9927 % | 0.6406 % | ACCEPT |
| IRFS7730PBF | **10.0001 %** | **9.0085 %** | **REJECT** | 0.4175 % | 0.5584 % | ACCEPT |

The ANN channel is dramatically better on IRFS — 10.00 % → 0.42 % on Vds — because
the artefact was in the C0 channel's fit, not the bench.

## 5. Timing and energy (G4) — reject 4/4

Scored against the **independent golden DPT**
(`tier3_validation.json#dpt_comparison.<metric>.golden`), not against the ROM's
own Tier-2 record. The older Tier-2 self-comparison survives only as
`G4_tier2_regression`, labelled `diagnostic only; never scored`.

Bands: 5 % relative with a 1.0 ps absolute floor (`timing.band_rel`,
`timing.band_abs`). Energy integrates the **signed** device current; the record
carries `energy_current_definition`, and a mismatch is reported as
`definition_mismatch` rather than a numeric error.

| Vendor | G4 timing/energy |
|---|:--:|
| EPC2216 | **REJECT** |
| CSD16412Q5A | **REJECT** |
| CPM2-1200 | **REJECT** |
| IRFS7730PBF | **REJECT** |

The per-metric rows (each timing and energy measurement with its own bar) live
in `gates.G4_timing_energy.detail` of each record. They are not restated here
because a summary of them would be a second, drifting copy of the verdict.

## 6. Speed (G5) — 20-pulse, adaptive

`speed:` section; a speed claim requires a measured effect plus a 95 % bootstrap
interval. A near-unity row is a reject.

| Vendor | Solver speedup | Wall speedup | Effect floor | Verdict |
|---|---:|---:|---:|---|
| CSD16412Q5A | 5.0000× | 2.9640× | 1.05 | ACCEPT |
| CPM2-1200 | 1.1286× | 1.0761× | 1.05 | ACCEPT |
| EPC2216 | 1.0554× | 1.0339× | 1.05 | ACCEPT |
| IRFS7730PBF | **0.9851×** | 1.0171× | 1.05 | **REJECT** |

Speed is a claim **at a frozen accuracy point on a declared workload**. There is
no universal speed figure for this project.

## 7. Charge (G6)

Charge reconstruction error against the emitted tables, budget 0.5 %
(`charge.budget_pct`, `recorded_baseline`).

| Vendor | Charge fit error | Budget | Verdict |
|---|---:|---:|---|
| EPC2216 | 3.51e-14 % | 0.5 % | ACCEPT |
| CSD16412Q5A | 6.62e-14 % | 0.5 % | ACCEPT |
| CPM2-1200 | 8.66e-14 % | 0.5 % | ACCEPT |
| IRFS7730PBF | 6.80e-14 % | 0.5 % | ACCEPT |

The error is at floating-point noise because the emitted charge *is* the
tabulated charge — this gate proves emission consistency, not physical accuracy.

## 8. Custom engine — G7 equivalence

The solver against the **same ROM executed by LTspice**, so the model term
cancels and only the engine is measured. Bar 2.0 % (`solver:`), scored with
**both arms resolved** (deck ceiling ÷ 4, recorded per record under
`equivalence`). The deck-step pair is shown beside it so the effect of sampling
stays visible.

| Vendor | Resolved Vds / Id | At deck step | Bar | Speed | Verdict |
|---|---|---:|---:|---:|---|
| EPC2216 | **0.15 / 0.24 %** | 0.39 / 0.19 % | 2.0 % | 8.85× | ACCEPT |
| CSD16412Q5A | **0.61 / 1.42 %** | 1.12 / 2.05 % | 2.0 % | 8.58× | ACCEPT |
| CPM2-1200 | **0.70 / 1.30 %** | 1.27 / 2.38 % | 2.0 % | 10.17× | ACCEPT |
| IRFS7730PBF | 2.71 / 3.55 % | 2.63 / 3.60 % | **4.0 %** (declared) | 8.60× | ACCEPT (relaxed) |

Source: `reports/comparison/<vendor>/solver_validation_t4ann.json` →
`comparison.solver_error_C_minus_B_resolved`. **3 of 4 pass the 2 % bar
outright; IRFS passes only under its declared 4 % relaxation**, whose reason is
recorded: its residual does not converge under a 20× refinement of both arms
(2.54 → 2.57 → 2.76 %) where the other three converge below 1.5 %, so it is a
model-reconstruction difference rather than a solve difference.

## 9. Custom engine — mechanics

Fixed-step DPT arm, compiled kernel. Source: the same records → `arms` and
`speed_capped`; speeds re-measured after the thermal-port binding.

| Vendor | Steps | µs / step | Solver vs LTspice |
|---|---:|---:|---:|
| EPC2216 | 7,978 | 5.32 | 8.85× |
| CSD16412Q5A | 8,058 | 5.17 | 8.58× |
| CPM2-1200 | 7,956 | 5.83 | 10.17× |
| IRFS7730PBF | 8,544 | 5.95 | 8.60× |

Kernel verification, from the engine's own test set:

| Check | Assertion enforced |
|---|---|
| Reference (Python) vs compiled kernel, per step | max node difference / scale **< 1e-6** (`tests/test_engine_fast.py`) |
| Analytic RC / RL / RLC responses | relative error **< 1e-6** (`tests/test_engine_solver.py`) |
| Same deck run in LTspice | asserted on byte-identical linear decks, same 1e-6 tolerance |
| Engine test set | passes under `PIECESPICE_LIVE=0`; the two skips are live-LTspice cross-checks |

These are the tolerances the suite enforces, not one-off measurements — a
tighter number quoted here would go stale the first time a case was added.

## 10. Converter benches

Time-weighted averages over the bench's settling window. The reference is the
golden arm on the same deck.

### 10.1 Buck — solver vs LTspice (Tier-4 model)

| Vendor | Solver Vout | Solver I_L | Solver eff. | Steps |
|---|---:|---:|---:|---:|
| EPC2216 | 5.3297 V | 1.0591 A | 99.71 % | 401,925 |
| CSD16412Q5A | 5.3506 V | 1.0786 A | 98.23 % | 200,957 |
| CPM2-1200 | 5.3746 V | 1.0828 A | 97.34 % | 181,629 |
| IRFS7730PBF | 5.3553 V | 1.0834 A | 97.54 % | 226,570 |

Recorded arms for comparison: golden 5.3077 V / 97.55 %, Tier-2 5.3053 V /
96.91 %, Tier-4 99.87 %.

### 10.2 Boost — solver and golden on the identical deck

| Vendor | Solver Vout | Solver eff. | Golden Vout | Golden eff. | ΔV | Δeff |
|---|---:|---:|---:|---:|---:|---:|
| EPC2216 | 23.9047 V | 95.40 % | 23.8897 V | 95.35 % | +0.015 V | +0.05 pp |
| CSD16412Q5A | 23.9865 V | 95.48 % | 23.9665 V | 95.44 % | +0.020 V | +0.03 pp |
| CPM2-1200 | 23.9714 V | 95.14 % | 23.9608 V | 95.10 % | +0.011 V | +0.04 pp |
| IRFS7730PBF | 23.9478 V | 95.48 % | 23.9360 V | 95.44 % | +0.012 V | +0.04 pp |

Specification: Vin 12 V, D 0.52, L 22 µH, Cout 22 µF, 12 Ω, 200 kHz. Loss-free
law gives 25.00 V; the measured 23.90–23.99 V is the loss stack (rectifier drop,
DCR, switch Ron).

### 10.3 Flyback — golden only

The solver **declines this deck by design**: a flyback needs a coupled inductor,
`engine/envelope.py` declares a linear one, so the deck raises
`UnsupportedConstruct: 'element:K'` and `engine/fallback.py` routes it to the
external engine. An uncoupled pair would model a different circuit.

| Vendor | Golden Vout | Golden eff. | Solver |
|---|---:|---:|---|
| EPC2216 | 3.9488 V | 79.56 % | N/A — `element:K` outside the envelope |
| CSD16412Q5A | 4.0369 V | 80.46 % | N/A — same |
| CPM2-1200 | 3.7158 V | 79.60 % | N/A — same |
| IRFS7730PBF | 3.8037 V | 80.74 % | N/A — same |

Specification: Vin 12 V, D 0.40, Np:Ns 1:0.625, Lp 100 µH, k 0.99, RCD clamp,
5 Ω. The loss-free law gives 5.00 V and the measurement is ~20 % below it —
larger than the rectifier drop and secondary DCR account for. **Open**: either
the bench runs in discontinuous conduction at this load or the clamp dissipates
more than intended. The number is published as measured, not adjusted.

### 10.4 Speedup — three pairings, measured

`scripts/run_speedup_benches.py` → `reports/comparison/speedup_benches.json`.
A ratio is reported only when **both** wall times were measured; a refused arm
records the exception rather than a substituted pair.

* **(ii)** is the solver claim: the same ROM, two engines.
* **(iii)** crosses two device models *and* two engines; the JSON labels it a
  bench-level figure, not a solver claim.
* **(i)** golden in LTspice vs golden in the engine is **N/A on every bench**:
  the vendor netlist carries `.param`, which the engine refuses by contract.

| Bench | (ii) T4_ann engine vs T4_ann LTspice | (iii) golden LTspice vs T4_ann engine |
|---|---:|---:|
| Buck, EPC2216 | 10.76× | 17.09× |
| Buck, CSD16412Q5A | 7.45× | 89.98× |
| Buck, CPM2-1200 | 7.74× | 11.63× |
| Buck, IRFS7730PBF | 6.34× | 6.51× |
| Boost, EPC2216 | 5.06× | 6.39× |
| Boost, CSD16412Q5A | 5.40× | 93.20× |
| Boost, CPM2-1200 | 5.38× | 6.72× |
| Boost, IRFS7730PBF | 3.04× | 3.31× |
| DPT, EPC2216 | 17.14× | 20.48× |
| DPT, CSD16412Q5A | 15.41× | 17.46× |
| DPT, CPM2-1200 | 18.28× | 19.35× |
| DPT, IRFS7730PBF | 21.48× | 22.53× |

The buck and boost arms are built from the ROM's tables because the emitted ANN
library states its channel as `G ... VALUE={}`, which the engine refuses — the
same reason the DPT bench was always table-built. Both arms now carry the deck's
inductor DCR and output ESR and run the deck's cycle count; before that the
engine was timed on a lighter, shorter circuit. Operating points agree:
buck 5.1532 V against 5.3077 V, boost 24.4101 V against 23.8897 V (EPC2216).

The 90× outliers are CSD16412Q5A, whose *golden vendor model* is extremely slow
in LTspice (22.6 s for the buck arm); the ratio measures that model's cost, not
a fast engine.

## 11. Summary — what passes

| Aspect | Result |
|---|---|
| Tier-2 static (G1) | 3 of 4 accept; IRFS misses its recorded baseline by 0.0913 pp |
| UROM C0 fidelity (G1/G2/G3/G6) | 3 of 4 |
| UROM ANN fidelity | **4 of 4** |
| Timing/energy (G4) | **0 of 4** — independent golden gate rejects every row |
| Speed (G5) | 3 of 4 (IRFS 0.9851× rejects) |
| Charge (G6) | 4 of 4, at floating-point noise |
| Engine equivalence (G7) | **3 of 4 at 2 %**; IRFS accepted under a declared 4 % relaxation |
| Engine speed (G7, same ROM) | 8.58–10.17× on the DPT; 6.34–10.76× buck; 3.04–5.40× boost |
| Buck converter | 4 of 4 complete, 97.2–99.8 % efficiency |
| Boost converter | 4 of 4 complete; solver within **0.02 V and 0.05 pp** of LTspice |
| Flyback converter | Golden 4 of 4; solver declines by envelope, recorded N/A |

**The one result that is not a partial pass:** G4 timing/energy rejects all four
vendors against the independent golden DPT, and controls the overall UROM
verdict. Everything else in this document is either an accept or a declared,
reasoned N/A.

## 12. Provenance

| Artifact | Contents |
|---|---|
| `reports/comparison/<vendor>/unified_validation.json` | Canonical UROM G0–G6, artifact manifest, hash verification |
| `reports/comparison/<vendor>/unified_ann_trap-default.json` | Keyed ANN basis, same gate set |
| `reports/comparison/<vendor>/solver_validation_t4ann.json` | G7 three-arm comparison, resolved and deck-step pairs, speed |
| `reports/comparison/<vendor>/converter_benches.json` | Buck / boost solver and golden arms, flyback golden + N/A reason |
| `reports/comparison/speedup_benches.json` | Three arms × three benches, both wall times and the quotient, with the `circuit_parity` caveat |
| `figures/rom/<library stem>/` | Golden vs **that** emitted `.lib`: `curves/` and `dpt/`, one folder per tier |
| `figures/solver/<library stem>/<bench>/` | Golden vs engine: `overlay.png`, `summary.png`, `errors.json` |
| `reports/comparison/<vendor>/tier3_validation*.json` | Tier-3 `v1` / `simplis` records |
| `reports/comparison/<vendor>/tier4_validation*.json` | Tier-4 ideal switch, LUT, thermal/efficiency N/A |
| `config/acceptance.yaml` | Every bar and its `recorded_baseline` / `project_decision` label |

Canonical records carry `artifact_manifest` with input and emitted-lib SHA-256
hashes plus `artifact_manifest_verified`; `emitted_lib_sha256` must match the
on-disk `.lib`. A number whose record hash does not match is not comparable with
one taken at a different accuracy point.
