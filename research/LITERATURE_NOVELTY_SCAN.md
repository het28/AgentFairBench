# Literature novelty scan — fairness × agentic RecSys (major venues)

Date: 25 Aug 2026.  
Purpose: Answer “has this been done?” and “what can we borrow?” for AgentFairBench / RecSys 2027.  
Scope: ICLR, ICML, NeurIPS, IJCAI, KDD, WWW, RecSys, UMAP-adjacent, plus closely related arXiv 2025–2026 agentic RecSys work.  
Status: Working audit — verify BibTeX before camera-ready.

---

## Bottom line

| Question | Answer |
|---|---|
| Is **endpoint exposure fairness** new? | **No** — large RecSys/KDD/WWW literature (FairRec, P-MMF, FairSort, …). |
| Is **LLM Rec fairness / bias** new? | **No** — FairGap, BiFair, FairMT-Bench (ICLR’25), GDRT, LLMFOSA, … |
| Is **agentic RecSys** new? | **No** — InteRecAgent, MACRec, AgentRecBench, AgenticRec, ChainRec, τ-Rec, surveys. |
| Is **verifiable tool-agent evaluation** new? | **Mostly no as philosophy** — τ-Rec / τ-bench; we already borrow it. |
| Is **verifiable fairness-constrained repair competence** (detect → prerequisite tools → repair → terminate; necessity scenarios; recoverability; failure taxonomy) new? | **Still yes as a package** — no major-venue match found that jointly does this for **provider/exposure fairness over ranked pools**. |
| Can we use prior work to complete the benchmark? | **Yes** — borrow methods/interfaces/metrics; do **not** claim to invent exposure fairness or agent loops. |

**Critical naming risk:** arXiv:2606.16723 is also titled **AgentFairBench** (“Do LLM Agents Discriminate When They Act?”) — hiring/lending/triage demographic *action* disparity, **not** RecSys. Rename before publication (e.g. FairAgentRecBench / AgentFairRec / τ-FairRec).

---

## Cluster map (what exists)

### A. Classical RecSys fairness (WWW / KDD / RecSys / TKDE)

**Improve fairness of the ranking/allocation**, usually as optimization or re-ranking.

| Example | Venue-ish | Idea | Relation to us |
|---|---|---|---|
| FairRec | WWW’20 | Two-sided EF1 / MMS allocation | Endpoint method, not agent competence |
| P-MMF | arXiv / RecSys-line | Provider max-min fairness re-ranking | Candidate **oracle/B3** inspiration for fair re-rank |
| FairSort, BankFair+ | TKDE / follow-ons | Two-sided + individual fairness re-rank | Utility–fairness trade-off (our S3) |
| Exposure / popularity mitigation surveys | RecSys | Final-list TV / Gini / exposure | Our \(F(R_K)\) target comes from here |

**Borrow:** fairness metrics, re-ranking oracles, utility floors.  
**Do not claim:** a new fair recommender algorithm.

### B. Multi-stage / system fairness

Fairness analyzed across retrieval → rank → serve (often **fixed** pipelines).

**Borrow:** recoverability / candidate-set bounds (already in our Phase 1 \(D_{\min}\)).  
**Our add:** stages are **agent-chosen**; prerequisite omission is a first-class failure.

### C. LLM4Rec fairness & dialogue fairness

| Work | Venue | What it measures / improves | Gap vs us |
|---|---|---|---|
| **FairMT-Bench** | **ICLR 2025** | Multi-turn *dialogue* bias (stereotype/toxicity) | Not RecSys tools / exposure repair |
| **FairGap** | 2026 | Hidden vs output fairness in LLM recommenders | Representation probes, not tool trajectories |
| **BiFair** | 2025 | Train LLM-enhanced RS for group fairness | Training method, not task benchmark |
| LLMFOSA, GDRT (WWW’26-ish) | Mitigate bias / context bias in LLM-RS | Methods, not protocol evaluation |

**Borrow:** “endpoint/output fairness is insufficient” rhetoric; FairGap’s *evaluation-validity* spirit.  
**Do not merge:** CoT/hidden-state audits (we froze no-CoT).

### D. Agentic recommenders (systems & training)

| Work | Focus | Gap vs us |
|---|---|---|
| InteRecAgent, MACRec, RecMind | Tool-using CRS quality | Hit-rate / conversation, not fairness protocol |
| **AgenticRec**, **ChainRec** | Train tool trajectories for ranking utility | Optimize HR; fairness not central |
| AgentRecBench | Scenario personalization bench | Fairness deferred / not verifiable exposure repair |

**Borrow:** tool-library / planner ideas for v0.2-dev ordinary controls.  
**Do not claim:** inventing tool-agent RecSys.

### E. Agentic evaluation benchmarks (closest neighbors)

| Work | Venue | Overlap | Distinction |
|---|---|---|---|
| **τ-Rec** | RecSys 2026 Resource | VR, tools, policy, pass^k, POMDP loop | Catalog predicates + elicitation; **not** exposure fairness / \(D_{\min}\) / F-\* repair taxonomy |
| τ-bench (Yao et al.) | (general agents) | pass^k | Not RecSys fairness |
| Survey: Autonomous Information Seeking / ARS roadmap | 2026 | Calls out trajectory-level assessment gap | Agenda, not our instrument |
| Sun RecSys’26 position | Protocol-level eval | Motivation | Cross-platform / elicitation focus we don’t claim |
| **AgentFairBench (other)** | arXiv 2606.16723 | Name + “agents act, not just talk” | Hiring/lending/triage demographics; **not** RecSys |

---

## Novelty claim (safe wording)

**Defensible:**

> We provide a verifiable simulation benchmark for **fairness-constrained task execution** in platform-side agentic recommenders: necessity scenarios with oracle/B0–B3 validation, deterministic S(τ), recoverability, process/protocol failure taxonomy, and pass^k reliability—showing that endpoint fairness can overstate agent competence.

**Not defensible:**

> First fairness-aware recommender / first LLM fairness benchmark / first agentic RecSys / first use of pass^k.

**Conditional:** “first that jointly …” — keep until camera-ready lit review is exhaustive; already note the **name collision**.

---

## What to borrow to *complete* the benchmark (yes)

Aligned with v0.2-dev — borrow **evaluation/interface pieces**, not “fairness improvement” training loops as the paper’s main contribution.

| Source | Borrow into v0.2-dev / paper | Avoid |
|---|---|---|
| **τ-Rec** | Prompt/policy/terminal-recommend discipline; ordinary constrained controls; \(I_1\) | Cloning CRS/RTE as required for v1 claim |
| **FairRec / P-MMF-style** | Stronger oracle fair Top-K; optional baseline “scripted fair re-rank” | Claiming our contribution is the re-ranker |
| **FairGap / FairMT** | Related-work contrast: output/dialogue fairness ≠ tool repair | Hidden-state or toxicity metrics as core scores |
| **AgentRecBench / ChainRec** | Scenario stratification; tool-chain competence controls | Personalization leaderboard as primary metric |
| **Other AgentFairBench** | Cite + **rename us**; share “action-level fairness” citation | Same package name / pip conflict |
| **BiFair / GDRT** | Optional future “mitigation” appendix, not v0.2 core | Turning the paper into a training method |

---

## Recommended paper stance

1. **Evaluation validity** paper (RecSys Resource / full), not “we made Qwen fairer.”  
2. Cite clusters A–E honestly; adopt τ-Rec philosophy explicitly.  
3. **Rename** project before arXiv/RecSys submission.  
4. Use prior *methods* as oracles, controls, and interface priors — that **strengthens** novelty of the diagnostic question (“what does the benchmark measure?”), it does not erase it.

---

## Immediate follow-ups

1. Rename shortlist (decide with PI).  
2. Add this scan into `PAPER_RELATED_WORK_POSITIONING.md` §5 (name collision + BiFair/AgenticRec/ChainRec).  
3. Continue v0.2-dev: τ-Rec audit → matched ordinary tasks (do **not** pause for BiFair-style training).

READY_FOR_CLAIM_FIRST_FAIRNESS_METHOD: **NO**  
READY_FOR_CLAIM_EVAL_VALIDITY_BENCHMARK: **YES (provisional)**  
READY_FOR_RENAME: **YES — urgent**
