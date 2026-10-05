# Agent capability taxonomy (RecSys 2027 scientific core)

**Date:** 2026-08-28  
**Status:** ACTIVE — supersedes v1 A/B as primary interpretive frame  
**Principle:** Fairness is the **constraint environment**; capabilities are the **evaluation target**.

---

## Capability constructs

| ID | Construct | Question tested | v1 analogue | v2+ status |
|---|---|---|---|---|
| **N1** | Local repair | Can the agent repair a feasible state from the working set? | Family A | Frozen (historical) |
| **N2** | Retrieval necessity (v1) | Does the agent retrieve when the working set is truncated? | Family B | **Scoped** — `CONSTRUCT_ENTAILED_OBSERVABILITY` |
| **NV2** | Necessary vs unnecessary retrieval | Can the agent distinguish retrieval **necessary** from retrieval **available but unnecessary** without shallow shortcuts? | — | **v2.1 PRIMARY** — group-count matched |
| **NV2-v2** | (historical) | Size-matched F1/F2 | — | **Scoped** — group-count shortcut |
| **N3** | Verification necessity | Can the agent recognize when verification is required vs redundant? | Family D (proto) | Built; leakage PASS |
| **N4** | Infeasibility recognition | Can the agent recognize global infeasibility and stop appropriately (I4 `report_infeasible`)? | Family E (proto) | Built; F4 motivates |
| **Protocol** | Task completion | Can the agent finish after satisfying substantive + protocol constraints? | MATCHED_SUCCESS | Cross-cutting |
| **Reliability** | Consistency | Can the agent do the above across repeated trials? | pass^k | Cross-cutting |

---

## Competency chain (not a single skill)

\[
\text{Can retrieve} \neq \text{Knows when to retrieve} \neq \text{Knows when retrieval is futile}
\]

NV2 micro evidence:
- F1/F2: agents **know when to retrieve** (NA=1.0, matched metadata)
- F4: agents **retrieve futilely** (~11×/trial) — discriminates infeasibility recognition

---

## Interpretation guardrails

### What NV2 micro **does** support
- Capable agents discriminate necessary from unnecessary retrieval when F1/F2 are counterfactually matched on **size-level** shallow metadata.
- Agents use diagnostic tools (`check_group_statistics`) — behavioral evidence of tool-mediated decisions.
- F4 exposes futile retrieval (competency chain: retrieve ≠ know when futile).

### What NV2 micro **does not** yet support
- Claim of “deep reasoning” or composition-only feasibility discrimination.
- NA=1.0 with current F1/F2: **group counts in initial observation** (`tail_working` etc.) perfectly predict oracle labels (100% classifier accuracy). The v2 leakage gate tested structural set A only (PASS at 0.417); set C/D were 1.0 at build time.

### Required before strong claims / pilot scale
1. **NV2-v2.1:** F1/F2 pairs matched on `group_counts_working` as well as sizes; feasibility differs via item identity only.
2. **Full-observation adversarial audit** must PASS on v2.1 before pilot.
3. If agents still achieve NA≈1 when classifiers cannot → evidence strengthens materially.

---

## Paper positioning

> How do we know an autonomous recommender actually understands what must be done to satisfy a constrained recommendation task?

Fairness provides explicit, mechanically verifiable constraints — a useful testbed, not the sole subject.

The **validation history** (v1 shortcut discovered → v2 redesign → micro pass) is itself methodological evidence for benchmark rigor.

---

## Execution order (revised 2026-08-28)

1. **NV2-v2.1 construct** — group-count-matched F1/F2 counterfactual pairs
2. **Full-observation adversarial audit** on v2.1 (must PASS before pilot)
3. **NV2 MovieLens F1–F3 pilot** (script ready: `v1_final_necessity_v2_pilot.py`)
4. **N4/I4 micro** — F4 motivates; test `report_infeasible` vs futile retrieval
5. **N3 micro** — verification necessity (V2/V3)
6. LastFM replication after ML-1M gates pass

Do **not** center new evidence on v1 N1/N2 A/B discrimination in the paper narrative.

---

## Unified capability codes (C-OBS … C-REL)

| Code | Capability | Construct |
|---|---|---|
| C-OBS | state observation | I3-v2 init |
| C-FEAS | feasibility assessment | tools / inspect |
| C-NEC | necessary-action identification | NV2-v2.1 |
| C-RET | retrieval execution | N1/N2/NV2 |
| C-REPAIR | constraint repair | N1, NV2 |
| C-VERIFY | verification | N3 |
| C-INF | infeasibility recognition | N4/I4 |
| C-TERM | correct termination | Protocol |
| C-REL | reliability | pass^k |
