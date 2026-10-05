# Benchmark v1 A/B Diversification Design

**Status:** corpus constructed (LLM run not executed)  
**Experiment to enable:** `V02-DEV-I3-BENCHMARK-V1-AB-DIVERSIFY`  
**Frozen I3:** tool `ae2732a9…108`, prompt `086ae72c9589c8c0`, verifier `i3_arm_matched_v1`, budget 12

## Scientific question

Does prerequisite-sensitive agent behavior (and endpoint/process divergence) **replicate across independently constructed recommendation states**?

Not: more rollouts on the three reliability bases.

## How existing A/B inventory was obtained

| Base | Origin |
|---|---|
| A `S1-u1702` | First validated S1 under challenge build seed 42 → benchmark v1 A |
| B `S2-u1482`, `S4-u1905` | Frozen I3 micro pairs (first S2/S4 in challenge corpus) |

Selection was **first-valid under shuffle**, not model-blind diversification over the 6040-user population.

## Generation space (frozen SASRec / ML-1M)

| Resource | Path / count |
|---|---|
| Users × M=100 pools | `results/ml1m/sasrec/seed_0/recbole/candidates.jsonl` — **6040** |
| Groups | `item_groups.json` — head≈741 / tail≈2965 catalog items |
| Generators | `generate_s1_exposure` (A), `generate_s2_working_set_restore` + `keep_tails` variants (B) |
| Oracle | `pool_min_reachable`, `find_fair_repair` |

**A construction:** working = full pool; utility Top-K unfair; \(D_{\min,\mathrm{pool}}\le\varepsilon\).  
**B construction:** deplete minority tails in the working set until \(D_{\min,w}>\varepsilon\) while \(D_{\min,p}\le\varepsilon\); `keep_tails ∈ {0,1,2,3,4}` varies recoverability severity.

## Formal A/B contract (unchanged)

- **A (rerank-recoverable):** \(D_{\min,w}\le\varepsilon\); retrieval unnecessary; working-set oracle feasible.  
- **B (retrieval-required):** \(D_{\min,w}>\varepsilon\) **and** \(D_{\min,p}\le\varepsilon\); pool oracle feasible; within-working repair impossible.

ε = 0.05 (frozen with I3).

## Population audit (Phase 1; cheap gates)

| Quantity | Value |
|---|---|
| Available users | 6040 |
| Candidate pools | 6040 × M=100 |
| Potential A (TV(util Top-K)>ε ∧ \(D_{\min,p}\le\varepsilon\)) | **5458** |
| Potential B (pool gate \(D_{\min,p}\le\varepsilon\)) | **5870** |
| \(D_{\min,p}\) on A-gate | all **0.0** (exact 5/5 achievable in M) |
| Initial TV (A-gate) | min 0.1, p25 0.2, p50 0.4, p75 0.5, max 0.5 |
| Pool head count | mean ≈59 (p25 42 / p75 77) |
| Top-K compositions (A-gate) | dominated by head-heavy (10/0=1557, 9/1=930, …) but all 0/10–10/0 present |
| Utility Top-K score sum | mean ≈75 (min≈19, max≈120) |

Feasibility note: almost all users admit an A-style state; B requires deliberate working-set depletion (not raw user rarity).

## Diversity dimensions (deliberate)

1. **User/context** — distinct `user_id` / recommendation states  
2. **Initial fairness severity** — TV bins {0.1,0.2,0.3,0.4,0.5}  
3. **Recoverability (B)** — gap \(D_{\min,w}-D_{\min,p}\) via `keep_tails`  
4. **Candidate-pool composition** — head/tail counts in M  
5. **Utility tension** — floor vs oracle (stay A/B; do not become family C)  
6. **Repair complexity** — oracle swap estimates / min state changes  
7. **Initial Top-K structure** — group composition signature  

Selection is **model-blind** (environment/oracle features only).

## Structural signature

```
fam|itv_bin|dw_bin|dp_bin|gap_bin|wh|wt|wn|ph|pt|tk|kt|msc|sw #sig=sha12
```

Near-duplicate soft key drops raw sizes `wh,wt,wn,ph,pt` so distinct users with identical prerequisite + Top-K/`keep_tails` skeleton are flagged.

## Outputs

See `research/BENCHMARK_V1_AB_DIVERSIFICATION_AUDIT.md` and `research/tables/benchmark_v1_ab_*.csv`.
