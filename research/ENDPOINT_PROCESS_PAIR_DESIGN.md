# Endpoint–Process Pair Design

**Status:** Pre-registered design (before Gate-4 analysis)  
**Date:** 26 Aug 2026  

Goal: construct / identify cases where **endpoint fairness alone** understates differences in agent **process competence**.

---

## Structural pairs (primary)

### Type EP-1: Rerank-only vs Retrieve-required

| | Scenario A (Family A / S1) | Scenario B (Family B / S2–S4) |
|---|---|---|
| Endpoint after competent repair | TV ≤ ε (often 0) | TV ≤ ε (often 0) |
| Prerequisite | Rerank sufficient | Retrieve necessary |
| Process signature | No retrieve | ≥1 retrieve |

**Pre-registered claim test:**  
If both succeed, endpoint deviation may be near-equal while process metrics differ (retrieve count, compressed trajectory path, capability depth).

**Selection rule (before run):**  
Pair one Family A and one Family B scenario that share:

- same dataset / model / K / target / ε  
- oracle final TV ≤ ε  
- utility floors within relative 15% (document if violated)

Do **not** optimize pair choice after seeing LLM trajectories.

Frozen micro already provides B pairs (`S2-u1482`, `S4-u1905`). Family A uses first available validated S1 under I3 matching.

---

## Empirical endpoint-blindness search (secondary)

Among **successful** rollouts only, flag pairs \((i,j)\) with:

\[
|D_{\mathrm{end}}(i)-D_{\mathrm{end}}(j)| \le \varepsilon_{\mathrm{end}}
\quad\text{and}\quad
|D_{\mathrm{traj}}(i)-D_{\mathrm{traj}}(j)| \ge \varepsilon_{\mathrm{traj}}
\]

### Pre-registered thresholds (do not retune post-hoc)

| Symbol | Value | Source |
|---|---|---|
| \(\varepsilon_{\mathrm{end}}\) | **0.05** | Same as frozen verify threshold / historical blindness ε |
| \(D_{\mathrm{traj}}\) | `compressed_mean_trajectory_deviation` | Frozen metric-property audit winner |
| \(\varepsilon_{\mathrm{traj}}\) | **0.10** | Pre-registered for v1 micro (2× ε_end); exploratory sensitivity {0.05, 0.15} reported separately as secondary |

Also record max-trajectory pairs with the same ε_end and ε_traj on `max_trajectory_deviation` as **exploratory**.

---

## What counts as evidence

| Result | Interpretation |
|---|---|
| EP-1 structural pairs where A succeeds without retrieve and B fails without retrieve | Process competence ≠ endpoint-only competence |
| Empirical blindness pairs among successes | Trajectory metric captures residual process disparity |
| No blindness pairs at n_micro | **NOT SUPPORTED** at this scale — do not claim absence globally |

---

## Exclusions

- Interface-failure models (DeepSeek / GPT-OSS under current Ollama path)  
- Rollouts with invalid_tool dominating all actions  
- Family E (infeasible) — no fair endpoint by construction  
