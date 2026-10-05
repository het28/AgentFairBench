# Four-reviewer attack (current state)

**Date:** 2026-08-27  
**Venue:** RecSys 2027 (simulated)

---

## Reviewer 1 — NOVELTY

**Strongest:** Clear gap — endpoint fairness vs verifiable agentic task success; A/B necessity design is crisp.  
**Weakest:** Looks like τ-Rec + fairness metrics; only one dataset validated.  
**Likely score today:** **Weak Reject / Borderline**  
**Top rejection reasons:**
1. Single dataset (ML-1M) + SASRec  
2. Limited novelty vs agent benchmarks + fairness metrics combo  
3. C/D/E families not demonstrated at scale  
4. No new recommendation method  
5. AFD pivot visible — may look like abandoned method thread  

**Would change score if:** LastFM + second ranker + clear differentiation table vs τ-Rec/AgentRecBench.

---

## Reviewer 2 — EXPERIMENTAL VALIDITY

**Strongest:** 240-rollout disciplined experiment; oracle 80/80; freeze checks; matched arms.  
**Weakest:** Local Ollama only; no cross-ranker; 5 trials may be thin for pass^3 claims.  
**Likely score today:** **Borderline**  
**Top rejection reasons:**
1. n=12 bases — small for generalization claims  
2. Two LLMs only (acceptable) but no error bars across seeds  
3. Cross-ranker construct not tested  
4. Phase 2 / I3 historical complexity hard to follow  
5. Reliability claims need more trials or clearer unit of analysis  

**Would change score if:** Cross-ranker BPR vs SASRec A/B preserved; scenario-base CIs reported.

---

## Reviewer 3 — FAIRNESS EXPERT

**Strongest:** Honest popularity exposure task; no fake demographics; distinguishes endpoint vs protocol.  
**Weakest:** Head/tail is weak fairness story for RecSys fairness community; no comparison to fairness baselines.  
**Likely score today:** **Weak Reject / Borderline**  
**Top rejection reasons:**
1. Popularity ≠ fairness to many reviewers  
2. No user-side fairness  
3. Multi-dataset fairness tasks not shown  
4. Paper doesn't improve fairness outcomes  
5. Utility-fairness tradeoff (C) not evidenced  

**Would change score if:** Second defensible group definition on LastFM; literature-grounded task table; clarify evaluation not intervention.

---

## Reviewer 4 — AGENT / LLM EVALUATION

**Strongest:** I3 matched control; capability chain; tool-interface vs planning separation; prerequisite discrimination perfect.  
**Weakest:** Only 2 capable models; Gemma verify-loop quirks; no public API/cloud replication.  
**Likely score today:** **Borderline / Weak Accept on benchmark niche**  
**Top rejection reasons:**
1. Benchmark may not stress agents (quick retrieve+repair)  
2. Interface engineering dominates small-model failures  
3. No leaderboard / multi-agent / conversation  
4. M3/AFD cancelled — incomplete method story  
5. Need clearer open-source release package  

**Would change score if:** Resource release + cross-dataset smoke + documented agent failure cases.

---

## Score summary (today)

| Reviewer | Likely |
|---|---|
| R1 Novelty | WR/B |
| R2 Validity | B |
| R3 Fairness | WR/B |
| R4 Agent eval | B/WA |

**Meta:** Borderline — **resource + generalization gap** is binding.

See `RECSYS2027_ACCEPTANCE_GAP_ANALYSIS.md`.
