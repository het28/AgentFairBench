# Related-benchmark comparison (paper table draft)

**Purpose:** Give a senior PC a one-screen answer to “how does this relate to existing benches?”  
**Claim style:** complementarity + new measurable failure modes — **not** “we beat NDCG on MovieLens.”

---

## Table 1 — What each line of work evaluates

| Benchmark / system class | Venue-ish | Agentic tools | Constraint / fairness | Process / necessity | Verifiable oracle constructs | Primary metrics |
|---|---|---|---|---|---|---|
| FairRec / P-MMF / FairSort-class | WWW/KDD/RecSys | No (re-rank/alloc) | Endpoint exposure / two-sided | No | No | Fairness + utility of final list |
| FairGap / FairMT-Bench / LLM4Rec fairness | ICLR/RecSys-line | Dialogue or list gen | Demographic / content bias | Weak / outcome | Rare | Bias scores, preference fairness |
| InteRecAgent / MACRec / RecMind | RecSys agent systems | Yes (CRS tools) | Usually not first-class | Coarse tool success | Limited | Hit / conversation quality |
| AgentRecBench / ChainRec / AgenticRec | Agent RecSys benches | Scenario / tool chains | Deferred or light | Tool-chain competence | Partial | Personalization / task success |
| τ-bench / τ-Rec (tool-agent eval) | Agent eval | Yes | Domain tasks, not Rec exposure | Trajectory success | Yes (task oracles) | Pass rate under policies |
| **AgentFairBench (ours)** | RecSys 2027 target | Yes (retrieve/repair/verify/finish/report) | C-FAIR + C-DIVERSITY (+ rejected families) | **N2/N3/N4 necessity** | **Yes (A0–A4 gates)** | `MATCHED_SUCCESS`, `NA(action)`, certificates |

**One sentence for the paper:** Existing benches optimize or score *outcomes* (utility, bias, dialogue success); we score whether an agent executed the *necessary constrained process*, under constructs that reject label leakage.

---

## Table 2 — Failure modes only we isolate (selling point)

| Failure mode | Visible to endpoint-only eval? | Visible here? |
|---|---|---|
| Never retrieve when local repair is impossible (N2-F1) | Often **no** (may still “finish”) | `MS(F1)=0`, `NA(retrieve)=0` |
| Over-retrieve when unnecessary (N2-F2 / always-repair) | Partially (utility hit) | `MS(F2)=0` despite endpoint OK |
| Futile retrieve under global infeasibility (N4-I1) | Weakly | Report rate vs futile retrieve |
| Prompting sensors without hard gates | Looks like “fairness-aware” | B1 ablation: still `MS(F1)≈0` |
| Constraint-family specificity | Fairness-only papers | C-DIVERSITY replication + NADM |

---

## Table 3 — Internal method comparison (not external SOTA)

| Baseline | Role | N2 F1 | N2 F2 | N4 I1 futile retrieve |
|---|---|---|---|---|
| B0 unconstrained LLM | System under test | Fail | OK abstain | Nonzero |
| B1 prompt-scaffold | “Just tell the model” | Fail | OK | Mixed |
| B2 always-repair | PCN-like always expand | OK | **Fail** | High |
| B3 NADM (ours) | Hard necessity gates | **OK** | **OK** | **Low** |
| Scripted oracle / offline NADM | Ceiling | OK | OK | OK |

This is the correct “comparison” section for RecSys: **controls that falsify simpler alternatives**, not a public leaderboard win.

---

## What a senior PC will ask (and honest answers)

| PC concern | Risk | Mitigation already in evidence |
|---|---|---|
| “Is this just another fairness re-ranker?” | High if branded only as fairness | Capability/necessity framing + diversity generalization |
| “Is N2 cherry-picked?” | Medium | Multi-domain, multi-ranker, two LLMs; C-DIVERSITY cell |
| “Can’t prompting fix it?” | Medium | B1 ablation fails |
| “Isn’t always-retrieve enough?” | Medium | B2 kills F2 / creates futile N4 retrieve |
| “Leakage / construct validity?” | High for any synthetic bench | A0–A4 gates; exclusion/coverage **rejected** when leaky |
| “Why no beat AgentRecBench numbers?” | Medium if reviewers force SOTA | Explicit non-claim: different dependent variable |
| “Naming collision AgentFairBench (arXiv non-RecSys)” | High | Rename before camera-ready |
| “Only two local models” | Medium | Scope honestly; gemma+qwen agreement is a strength |

---

## Acceptance realism (blunt)

**Not “in the air” if the paper claims:**  
*Endpoint success is insufficient for constrained agentic recommendation; necessity-aware evaluation + hard gating closes a systematic F1 failure that prompting and always-repair do not.*

**Would look weak / rejectable if the paper claims:**  
*We propose a new SOTA fair recommender / we outperform all agent benches on Hit@K.*

**Bar for a strong RecSys accept:**  
1. Clear positioning table (above).  
2. Main result: B0 vs B3 with CIs (done).  
3. Ablations B1/B2 (done).  
4. ≥1 non-fairness family with NADM (C-DIVERSITY run; construct A0–A4 PASS, RF≈0.58).  
5. Honest limitations + rename.

With (1)–(5), a senior PC can treat this as a **solid systems/eval contribution**. Without the diversity×NADM cell and without the comparison table, it looks like a fairness-gated agent demo — still interesting, easier to desk-reject as incremental.

---

## C-DIVERSITY × NADM run card (in progress / results)

| Item | Value |
|---|---|
| Corpus | `research/necessity_v21_ml1m_diversity/scenarios.jsonl` (20 pairs / 40 scenarios) |
| Matching | Utility-matched F1/F2 (`|Δ score_sum|` mean ≈ 0.62) |
| Gates | A0–A4 **PASS**; RF bal-acc **0.575** (threshold 0.85) |
| LLM cells | D1 qwen3:32b B0 vs B3; D2 gemma3:27b B0 vs B3 |
| Offline ceiling | F1 retrieve=1, F2 retrieve=0 under scripted NADM |

**PC reading of a positive diversity×NADM result:** “The F1 failure is not fairness-specific; hard necessity gating transfers.”  
**PC reading if diversity×NADM failed while fairness succeeded:** still publishable as scope limit, but weakens generalization claim — treat as required for a strong accept.
