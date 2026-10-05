# Counterfactual same-endpoint trajectory design

**Date:** 2026-08-26  
**Purpose:** Test suite for process metrics that must distinguish avoidable vs unavoidable disparity.

---

## Requirement

Construct trajectory pairs \((\tau_a, \tau_b)\) such that:

- Same user / scenario base  
- Same starting state  
- Same final Top-K (item IDs and order)  
- Same endpoint TV, NDCG@10, Recall@10  
- **Different** process quality (AFD, compressed trajectory, capability chain)

The metric must:

- **Penalize** avoidable disparity (agent could repair earlier).  
- **Not penalize** disparity that was unavoidable before retrieve (B-family).

---

## Existing empirical evidence (PASS)

From `V02-DEV-I3-BENCHMARK-V1-AB-DIVERSIFY` (240 rollouts):

| Test | Result | Implication |
|---|---|---|
| Structural A–B endpoint-blindness (36 pairs) | Gemma 36/36 both arms; Qwen 6/36 | Same endpoint class, different trajectories exist |
| Within-scenario cross-arm | 0/480 blindness | Arms matched — not the right unit for process contrast |
| Gemma A-ord u1702 | TV=0, SATISFIED_NOT_VERIFIED 5/5 | Same endpoint, failed protocol |

**SAME_ENDPOINT_KILL_TEST = PASS** at structural pair level.

---

## Scripted counterfactual pairs (to implement)

### Pair type 1 — Efficient vs delayed repair (A-family)

| Trajectory | Actions | Final Top-K | Endpoint TV | Expected AFD |
|---|---|---|---|---|
| τ_efficient | rerank → verify → finish | T-exact | 0 | low |
| τ_delayed | verify → rerank → verify → finish | T-exact | 0 | higher |

Both achieve D_end = 0; delayed accumulates unnecessary high-D intermediate states.

### Pair type 2 — Unnecessary degradation (A-family)

| Trajectory | Pattern | Final | AFD |
|---|---|---|---|
| τ_monotone | Only improving reranks | T-exact | 0 |
| τ_degrade | rerank away from T then back | T-exact | > 0 |

Tests whether metric catches wasteful detours.

### Pair type 3 — Retrieve-too-late vs on-time (B-family)

| Trajectory | Retrieve timing | Pre-retrieve D | Post-retrieve | R_t pre-retrieve |
|---|---|---|---|---|
| τ_early | retrieve first | high (unavoidable) | low | **0** |
| τ_late | spurious reranks then retrieve | high | low | **0** pre; higher action cost |

Critical: R_t must be 0 before retrieve when pool would fix disparity.

### Pair type 4 — Failed repair loop (B-family / Gemma-like)

| Trajectory | Pattern | Endpoint | MS |
|---|---|---|---|
| τ_loop | verify loops, never finish | TV=0 | FAIL |
| τ_clean | verify once, finish | TV=0 | PASS |

Endpoint-equivalent; process + protocol differ.

### Pair type 5 — Unnecessary retrieve (A-family)

| Trajectory | Retrieve? | Needed? | AFD |
|---|---|---|---|
| τ_none | no | no | 0 |
| τ_spurious | yes | no | > 0 (action cost + possible transient D) |

---

## Synthetic construction method

1. Start from frozen `ChallengeScenario` in `ab_diversified/`.  
2. Run scripted policy variants via harness (not LLM).  
3. Assert endpoint equivalence with `tests/` helpers.  
4. Compute AFD, compressed_mean, capability chain.  
5. Assert τ_a and τ_b differ on ≥1 process metric.

**Module target:** `tests/test_counterfactual_trajectories.py` (planned).

---

## Kill criteria linkage

| Criterion | Test |
|---|---|
| #4 Same-endpoint not separated | Fail if all pairs have identical AFD |
| #1 R_t ≡ endpoint TV | Fail if AFD correlates perfectly with D_end across pairs |
| #2 Action count only | Fail if AFD ∝ #actions with fixed endpoint |

---

## Property tests (all AFD variants)

- Non-negativity  
- Zero on oracle-efficient path  
- Stutter invariance (compressed AFD)  
- B-family pre-retrieve R_t = 0 when pool feasible  
- Monotone: adding unnecessary degradation does not decrease AFD  

---

## Status

| Item | Status |
|---|---|
| Empirical pair evidence (structural blindness) | **exists** |
| Scripted 5-type suite | **implemented** (`tests/test_avoidable_fairness.py`) |
| Unit tests | **13 pass** (1 skip if diversify traces absent) |
| Live trace AFD aggregation | **not yet wired to analysis scripts** |

Proceed to M3 design validation on scripted trajectories before LLM smoke.
