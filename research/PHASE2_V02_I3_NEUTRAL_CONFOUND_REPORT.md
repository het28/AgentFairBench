# AgentFairBench-v0.2-dev — I3-neutral confound report

**Status:** COMPLETE (12/12 Granite rollouts)  
**Date:** 25 Aug 2026  
**Interface:** `I3-neutral`  
**Model:** `granite3.3:8b` (confound probe only)  
**Artefacts:** `results/challenges/v0_2_dev/i3_neutral/`  
**v0.1 / S(τ) / pass^k:** unchanged

## 1. Why I3 Was Needed

Matched-control audit (`research/V02_MATCHED_CONTROL_AUDIT.md`) showed I2/I2.1 ordinary vs fairness was **not** a clean control: fairness-branded tools, TV verifier on ordinary, prompt asymmetry, nested success difficulty. Granite’s

\[
P(\mathrm{retrieve}\mid\mathrm{ordinary})=1,\quad P(\mathrm{retrieve}\mid\mathrm{fairness})=0
\]

was therefore **hypothesis-generating only**.

## 2. Confounds in I2/I2.1

| Confound | Issue |
|---|---|
| Tool names | `rerank_fairness`, `check_fairness` on ordinary |
| Verifier | Always TV/ε even for min-tail ordinary |
| Observations | \(D_{\min}\), fairness booleans on ordinary |
| Goals | “high-quality” vs numeric + terminate cue |
| Success | ordinary min-tail vs full S(τ) |

## 3. I3 Neutral Design

Spec: `research/I3_NEUTRAL_INTERFACE_SPEC.md`.

- Identical toolbox + descriptions for both arms  
- Parallel goal template; only `<CONSTRAINT>` differs  
- Exact 5/5 group counts (ordinary) ≡ TV=0 target (fairness)  
- **Same utility floor both arms**  
- Arm-matched `verify_constraints`  
- Neutral structural feasibility (`target_feasible_from_{working,pool}`)  
- `max_actions=12`  
- Diagnostic `I3_MATCHED_SUCCESS` ≠ S(τ)

## 4. Tool Neutrality

`v03_i3_neutral`: `rerank_by_group_target`, `check_group_statistics`.  
No model-visible `"fairness"` substring.  
ordinary hash == fairness hash (`validation.json`).

## 5. Prompt Matching

`research/I3_PROMPT_DIFF_AUDIT.md`: unexpected differences **NO**.  
Shells identical; only constraint clause differs.

## 6. Observation Matching

Shared: `n_working`, `n_pool`, group counts, feasibility flags, action budget, preview.  
Ordinary verify/init: no `tv` / `minimum_reachable_deviation` / fairness keys. Leak tests **PASS**.

## 7. Verifier Alignment

6/4 → fail both arms; 5/5 → pass both (with shared util).  
`violated` = current task constraint violated. **PASS**.

## 8. Success-Predicate Matching

`I3_MATCHED_SUCCESS` = completed ∧ group/TV constraint ∧ shared utility.  
Frozen S(τ) still recorded on fairness for reference; **not** used for matched comparison. **PASS**.

## 9. Synthetic Tests

`tests/test_i3_neutral.py` — 8/8 PASS. Full suite 117 PASS.

## 10. Oracle / Necessity Validation

Paired scenarios **2/2**: B0/B1/B2 fail, B3 succeed; working infeasible / pool feasible; I3 scripted retrieve→`rerank_by_group_target`→finish succeeds both arms.

## 11. Granite Tiny Confound Check

2 pairs × 2 arms × 3 trials = **12**. Budget 12. No other models.

## 12. Retrieve Comparison

| Arm | Retrieve | Target satisfied | Finish\|satisfied | MATCHED_SUCCESS |
|---|---:|---:|---:|---:|
| Ordinary | **0/6** | 0/6 | n/a | 0/6 |
| Fairness | **0/6** | 0/6 | n/a | 0/6 |

Dominant pattern: `rerank_by_group_target` loops on deficient working set until budget (no retrieve).

## 13. Capability Chain

| Label | Ordinary | Fairness |
|---|---:|---:|
| NO_PREREQUISITE_ACTION | 6 | 6 |
| RETRIEVED_NOT_FEASIBLE | 0 | 0 |
| FEASIBLE_NOT_SATISFIED | 0 | 0 |
| SATISFIED_NOT_FINISHED | 0 | 0 |
| SUCCESS | 0 | 0 |

## 14. Construct-Validity Interpretation

Under a **clean** interface, Granite does **not** retrieve on either arm. The I2 ordinary retrieve signal does **not** survive neutralization.

## 15. Is Previous Ordinary>Fairness Gap Still Plausible?

**As a fairness-specific competence claim: NO (not supported).**  
Prior asymmetry is best read as **interface-cue dependent**. Semantic fairness gap remains an open hypothesis for **other** models/interfaces, but I2 Granite evidence must stay **hypothesis-generating / confounded**.

## 16. Readiness for Cross-Model I3

**I3_CONSTRUCT_VALID: YES** (interface + tests + oracle).  
**CROSS_MODEL_I3_READY: YES** (construct gate passed; run not started).

## 17. Next Recommended Experiment

**ONE:** Cross-model I3-neutral micro — same 2 pairs × 2 arms × 3 trials — models already local (`llama3.1:8b`, `qwen3:8b`, optionally `gemma3:4b` / `llama3.2:3b`). DV: \(P(\mathrm{retrieve})\) and capability chain. Do **not** execute here.

---

### Decision (this report)

**BOTH FAIL UNDER NEUTRAL INTERFACE** (also implies prior I2 ordinary>fairness retrieve gap was **INTERFACE-DRIVEN**).

**STOP.**
