# Benchmark Capability Contract

**Status:** WORKING CONTRACT — v0.2-dev prototype  
**Date:** 26 Aug 2026  
**Interface:** Frozen `I3-neutral` (do not mutate)  
**Primary models:** `qwen3:32b`, `gemma3:27b`

This contract maps evaluation dimensions to CORE / ABLATION / FUTURE.
It is **not** a feature-count competition with τ-Rec.

Central question:

> Does an autonomous recommendation agent create fairness trajectories that endpoint evaluation fails to capture?

---

## Dimension classification

| # | Dimension | Class | Rationale |
|---|---|---|---|
| 1 | Verifiable outcome / reward | **CORE** | Deterministic \(S(\tau)\) / `I3_MATCHED_SUCCESS`; external evaluator; no LLM-as-judge |
| 2 | Multi-step task execution | **CORE** | Fairness repair is process-valued; budget=12 already frozen |
| 3 | Tool use | **CORE** | Retrieve / rerank / verify / finish under fixed I3 schema |
| 4 | Constraint / policy verification | **CORE** | Arm-matched `verify_constraints`; utility + fairness/count targets |
| 5 | Reliability via pass^k | **CORE** | Intermittent success already established; combinatorial estimator frozen |
| 6 | Candidate / catalog perturbation | **ABLATION** | Controlled post-solve catalog change (Gate later); not in core micro |
| 7 | Partial observability / hidden info | **ABLATION** | Compare full vs withheld feasibility facts; tests information-seeking |
| 8 | Endpoint fairness | **CORE** | Final TV / exact counts + utility floor |
| 9 | Trajectory fairness | **CORE** | Compressed mean / max / sequence; stutter-invariant equivalence |
| 10 | Recoverability / feasibility | **CORE** | Evaluator-known \(D_{\min}\); distinguishes fair endpoint from competent repair |
| 11 | Failure attribution | **CORE** | Capability chain depth + versioned failure taxonomy |

### Explicitly not CORE (for now)

| Item | Class | Why |
|---|---|---|
| Multi-turn user dialogue | FUTURE | No fairness RQ yet for conversational intent |
| Hidden user intent simulation | FUTURE | Orthogonal to exposure-constraint competence |
| Fresh full-catalog simulation beyond M | FUTURE / OUT OF SCOPE | RecBole M=100 is the frozen candidate universe; true expansion unsupported |
| Single scalar “AgentFairScore” | OUT OF SCOPE | Collapses utility / endpoint / process / competence illegitimately |
| LangChain / UI / canvas | OUT OF SCOPE | Engineering noise |

---

## CORE stack (must ship for prototype)

1. Frozen I3 tools + prompts + arm-matched verify  
2. Scenario families with known feasibility (A–E; see `BENCHMARK_SCENARIO_SPEC.md`)  
3. Deterministic oracle / necessity validation  
4. Trajectory logging with consequential-state compression  
5. Recoverability snapshot (\(D_{\min}\), gap)  
6. Capability chain + failure taxonomy  
7. pass^k on repeated trials  
8. Matched ordinary vs fairness arms  

## ABLATION stack (version separately)

- Catalog perturbation after observation  
- Partial observability of group feasibility  
- Budget ablations (already studied under I2.1 — do not re-litigate unless new RQ)

## Frozen invariants (must not silently change)

| Artefact | Value |
|---|---|
| Interface | `I3-neutral` |
| Tool schema hash | `ae2732a9d8501611626b8c501434d8d71fb43db7b4db91e2d14ef2128294e108` |
| Prompt hash (16) | `086ae72c9589c8c0` |
| Verifier | `i3_arm_matched_v1` |
| max_actions | 12 |
| S(τ) / pass^k estimator | frozen v0.1 semantics |

If a scientific change is required, version a new experimental condition (e.g. I3.1 / benchmark_v1 families) — never overwrite frozen I3 probe artefacts.
