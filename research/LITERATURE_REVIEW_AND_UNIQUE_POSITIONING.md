# Literature Review & Unique Positioning (Senior Analysis)

**Date:** 2026-10-05  
**Purpose:** External literature pass + reject-resistant paper identity for RecSys 2027  
**Status:** Evidence-aligned proposal (no new experiments in this document)

---

## 0. Executive verdict

The field has three mature clusters that **do not cover** what AgentFairBench already measures:

| Cluster | What they optimize / evaluate | What they miss |
|---|---|---|
| **A. Agentic RecSys accuracy** | HR/NDCG, tool routing for preference | Constraint process competence; matched necessity |
| **B. Verifiable conversational RecSys** | Catalog predicates, pass^k, policies | Prerequisite retrieval, verification selectivity, matched F1/F2 |
| **C. Fairness of LLM recommenders** | List similarity / rerank / prompt repair | Tool trajectories under operational constraints |
| **D. General agent process eval** | Trajectory quality, corrupt success, feasibility | RecSys slate constraints + base-ranker pools + leakage audits |

**Closest rival:** PCN-Rec (2026) — proof-carrying constrained recommendation with deterministic verifier + repair.  
**Why we still have a white space:** PCN-Rec *externalizes* competence to a repair oracle so the slate becomes compliant. It does **not** test whether the agent itself recognized when retrieval was necessary, when verification was necessary, or when the task was globally infeasible. It also lacks matched counterfactuals and adversarial leakage gates.

**Thesis that is hard to reject (if executed cleanly):**

> Endpoint-compliant recommendations are not trustworthy under constraints unless the agent’s *procedural capabilities* are diagnosed with shortcut-resistant constructs **and** enforced by a necessity-aware decision layer that improves process success without oracle label leakage.

That gives the professor what they asked for (method → reduce bias / raise trust) without collapsing into “another fairness dataset paper.”

---

## 1. Cluster A — Agentic RecSys for accuracy

### AgentRecBench (Shang et al., NeurIPS 2025 D&B)
Interactive textual simulator; classic / cold-start / evolving-interest; HR@{1,3,5}; modular agent framework.  
**Evaluates:** information gathering for preference ranking.  
**Does not evaluate:** fairness/diversity as hard process constraints; necessity of retrieve vs repair; infeasibility recognition; matched counterfactuals.

### ChainRec (2026)
Planner learns to route tool chains (SFT + preference opt) on AgentRecBench.  
**Contribution type:** adaptive tool routing for evolving interests.  
**Gap vs us:** outcome is still ranking accuracy, not constraint-process trust.

### InteRecAgent (Huang et al. / Microsoft RecAI)
Tool-augmented CRS: query / retrieve / rank + memory bus + plan-first + reflection.  
**Evaluates:** traditional Recall/NDCG style outcomes on CRS tasks.  
**Gap:** no standardized necessity constructs; no adversarial construct validation.

### RecMind / MACRec / Agent4Rec / AgenticRec / RecThinker / RecRM-Bench
Variant families of planning, multi-agent simulation, list-wise GRPO, reward models for agentic RecSys.  
**Shared pattern:** optimize **final ranking quality** (and sometimes tool efficiency).  
**Shared gap:** “Did the agent use a tool?” ≠ “Was that tool *necessary* under a constrained state?”

**Senior read:** Cluster A saturates the “agents beat static recommenders on HR” story. A RecSys reviewer in 2027 will not be impressed by another HR@K agent paper unless the *evaluation target* is new.

---

## 2. Cluster B — Verifiable / policy-constrained agentic RecSys

### τ-Rec (2026)
Verifiable conversational agentic RecSys; catalog predicates; reveal-tagged elicitation; pass^k reliability; multi-model cliff (~57% pass^1). Replaces LLM-as-judge with verifiable rewards.  
**Strength:** reliability under constraints; RecSys-native.  
**Gap:** success = final constraint/policy satisfaction across dialogue. It does **not** isolate:
- prerequisite retrieval necessity (local repair insufficient),
- verification selectivity (when verify is required vs redundant),
- matched F1/F2 counterfactuals with leakage audits,
- endpoint-vs-capability disagreement (`MATCHED_SUCCESS`).

### MATCHA (Hui et al., 2025)
Multi-agent CRS with risk control / jailbreak defense (~97.9%).  
**Trust angle:** safety of conversation, not constraint-process competence on ranking slates.

### PCN-Rec (2026) — **primary methodological competitor**
Pipeline: candidate window → LLM propose → structured certificate → **deterministic verifier** → **deterministic constrained-greedy repair** if fail → audit. Explicitly separates window-infeasible users from method failure. Constraints: long-tail / head limits / genre diversity.  
**Why reviewers will compare us to this:**
- constrained recommendation,
- deterministic verification,
- feasibility reporting,
- trust / governance framing.

**Decisive differentiators (must be crystal-clear in Related Work):**

| Axis | PCN-Rec | AgentFairBench + proposed method |
|---|---|---|
| Who holds competence | Deterministic repair *after* LLM | Agent decision process itself |
| Evaluation unit | Final compliant slate (± feasibility filter) | `MATCHED_SUCCESS`, NA(retrieve/verify), futile retrieval |
| Construct design | Feasible vs infeasible users in window | Matched F1/F2, V-states, I1/I2/I3 with A0–A4 leakage gates |
| Failure mode studied | Proposal fails verify → repair fixes | Endpoint looks fine / repair loops while capability fails |
| Method goal | Guarantee compliance given feasibility | Teach / enforce *when* to retrieve, verify, report |

If our method is “always call the repair oracle,” we become a weaker PCN-Rec. **Do not do that.**

---

## 3. Cluster C — Fairness / bias for LLM recommenders

### FaiRLLM (Zhang et al., RecSys 2023)
Sensitive-attribute prompt divergence (Jaccard/SERP/PRAG; SNSR/SNSV). Music/movies.  
**Object:** RecLLM text generations under demographic prompts.  
**Not:** tool-using constrained agents; process necessity.

### SPRec / FACTER / LLM4Rerank / IFairLRS / iAgent
Debiasing via self-play, conformal prompt repair, multi-aspect CoT rerank, item-side fairness rerank, user-side shield agents.  
**Shared pattern:** improve fairness metrics of **lists or prompts**.  
**Gap:** none isolate *procedural* failures that produce unfair/undiverse lists under tool budgets (never retrieve when needed; futile retrieve when infeasible; verify wrongly).

**Senior read:** Calling the paper “a fairness benchmark” invites “incremental over FaiRLLM / constrained reranking.” Frame fairness/diversity as **constraint families** for trustworthy agency.

---

## 4. Cluster D — Process evaluation outside RecSys (important, under-cited in RecSys)

### TRAJECT-Bench (2025)
Trajectory-aware tool use: selection, arguments, order/dependencies + final Acc.  
**Gap:** not RecSys constraints; not matched necessity of retrieve-vs-repair.

### AgentProcessBench (2026)
Step-level human labels for tool trajectories; PRM evaluation.  
**Gap:** open-domain agents; no RecSys slate constraints / ranker pools.

### Procedure-aware / “Corrupt Success” (2026)
Final task success can hide policy violations, fabricated claims, inconsistent tool use.  
**Conceptual ally:** endpoint success ≠ trustworthy process.  
**Gap:** not constrained recommendation; not matched counterfactual necessity.

### Feasibility awareness / FeasiGen (2026)
Remove critical tools → test whether agents STOP vs false-continue (23–74% false continue).  
**Conceptual ally to our N4.**  
**Gap:** tool-removal infeasibility ≠ **constraint infeasibility inside a fixed candidate pool** with utility floors; no RecSys fairness/diversity operators.

### Evidence Necessity Evaluation (RAG tooling)
Counterfactual necessity of evidence for claims.  
**Conceptual ally to necessity thinking.**  
**Gap:** RAG claims, not recommendation actions.

**Senior read:** RecSys has not absorbed this 2025–2026 process-eval wave. Importing it *correctly* (matched constructs + leakage audits + RecSys constraints) is a real contribution — **if** we cite Cluster D and show RecSys-specific hardness (ranker pools, TV/diversity, utility floors).

---

## 5. What is actually unique (no hype)

After this pass, the **intersection that remains empty** is:

1. **Matched counterfactual states** for recommendation tool necessity (F1 vs F2), not just success/fail tasks.  
2. **Adversarial construct validation (A0–A4)** with leakage classifiers before LLM evidence.  
3. **Capability-aware success** (`MATCHED_SUCCESS`) vs endpoint utility+constraint success → **endpoint blindness**.  
4. **Three complementary procedural capabilities** in one RecSys tool interface: prerequisite retrieval (N2), verification selectivity (N3), infeasibility recognition (N4).  
5. **Cross-domain / cross-ranker replication** under frozen protocols (ML-1M, LastFM, Amazon, Yelp; BPR/LightGCN/SASRec where valid).  
6. **Constraint generalization** with honest rejects (C-DIVERSITY supported-with-scope; coverage/exclusion rejected at gate).

No paper above jointly owns (1)–(6). PCN-Rec owns deterministic compliance; τ-Rec owns verifiable dialogue constraints; FeasiGen owns tool-removal stop decisions; FaiRLLM owns sensitive-prompt fairness.

---

## 6. The reject-resistant paper identity (C1 + C2)

### Working title options
1. **Capability Certificates for Constrained Agentic Recommendation** *(recommended)*  
2. Endpoint Success Is Not Trust: Diagnosing and Enforcing Procedural Capability in Constrained RecSys Agents  
3. Necessity-Aware Agents for Trustworthy Constrained Recommendation

### One-sentence claim
We show that constrained agentic recommenders can satisfy fairness/diversity endpoints while failing necessary process actions, and we introduce a **necessity-aware decision layer** that improves process-certified success—and thereby trustworthy constraint satisfaction—without access to oracle construct labels.

### Contributions (exactly three; reviewer-friendly)

**C1 — Benchmark / protocol (already evidenced)**  
AgentFairBench: verifiable, leakage-audited constructs for N2/N3/N4; `MATCHED_SUCCESS`; endpoint-blindness measurement; multi-domain/ranker evidence.

**C2 — Method (supervisor ask; to implement)**  
**Necessity-Aware Decision Module (NADM):** a lightweight decision model over *A4-safe observables* that gates retrieve / verify / report-infeasible / repair, then lets the LLM act inside the gated action set (or executes a scripted policy).  
Evaluated for lifts in NA, MS, futile-retrieval ↓, endpoint constraint satisfaction ↑, utility not collapsed.

**C3 — Trust artifact**  
Every rollout emits a **Capability Certificate**: inferred necessity class, actions taken, verifier outcomes, endpoint vs matched success. This is the “trustability” object your supervisor asked for — stronger than “we reduced TV.”

### What NADM is *not*
- Not PCN-Rec’s always-on deterministic repair (that hides agent failure).  
- Not FACTER prompt repair for demographic wording.  
- Not “fine-tune LLM until HR rises.”  
- Not CRC revived as a vague controller.

### What NADM *is* (unique mechanism)
A **decision model trained/validated on matched constructs but deployed without F1/F2/V/I labels**, using only features that failed to leak under A4 (or explicitly held-out non-leaky feature sets). It answers:

- P(retrieve necessary | observables)  
- P(verify necessary | observables)  
- P(globally infeasible | observables)  

Then enforces a policy:

```
if p_infeasible > τ_I: force report_infeasible
elif p_retrieve > τ_R: force retrieve before finish
elif p_verify > τ_V: force verify before finish
else: allow local repair / finish under verifier
```

Optional LLM still chooses *how* to repair/retrieve; NADM decides *whether the capability is required*. That is agentic + decision-model + bias/trust in one stroke.

---

## 7. Why this is a reviewer’s nightmare (attack map)

| Likely reject reason | Pre-emption |
|---|---|
| “Just another fairness benchmark” | Fairness is one constraint family; core object is procedural capability + certificates |
| “τ-Rec already does verifiable constraints” | Different competence: dialogue predicates vs matched tool necessity + endpoint blindness |
| “PCN-Rec already does verify+repair” | They guarantee slate compliance via external repair; we diagnose/enforce *agent* necessity without oracle labels |
| “TRAJECT/AgentProcessBench already do process eval” | Not RecSys constraints; no A4 leakage; no ranker-pool infeasibility |
| “Method is just prompting” | NADM is a calibrated decision layer with ablations vs prompt-only / always-repair / unconstrained LLM |
| “NA≈0 means models are dumb” | Claim scoped: under verified interface + two local models; method partially remediates |
| “Small scenario bases” | Base-clustered bootstrap CIs; honest scope; multi-domain replication as robustness |
| “Name collision AgentFairBench” | Rename publicly to CapabilityCert-Rec / AgentCapBench; keep repo private name if needed |
| “No SOTA closed models” | Limitation + optional API pilot later; local reproducibility is a feature for RecSys |

---

## 8. Related-work table (camera-ready skeleton)

| Work | Verifiable eval | Tool traj. | Prerequisite necessity | Verify selectivity | Infeasibility | Matched CF | Leakage audit | Multi-domain RecSys | Method for trust |
|---|---|---|---|---|---|---|---|---|---|
| AgentRecBench | endpoint HR | yes | no | no | no | no | no | yes | routing (ChainRec) |
| RecBench+ | query conditions | weak | no | no | no | no | no | yes | — |
| InteRecAgent | Recall/NDCG | yes | no | no | no | no | no | limited | reflection |
| τ-Rec | predicates + pass^k | yes | no* | no* | partial (policy) | no | no | conversational | — |
| MATCHA | safety metrics | yes | no | no | no | no | no | games CRS | risk agents |
| PCN-Rec | deterministic verify | limited | no | verify-as-gate | window feasibility | no | no | yes | repair+certificate |
| FaiRLLM | fairness similarity | no | no | no | no | prompt pairs | no | music/movies | — |
| FeasiGen | stop vs continue | yes | n/a | n/a | tool-removal | constructed | human check | no | multi-agent helps |
| Corrupt Success | procedure integrity | yes | no | no | no | no | no | no | — |
| **Ours** | endpoint + MS | yes | **N2** | **N3** | **N4** | **yes** | **A0–A4** | **yes** | **NADM + Capability Certificate** |

\*τ-Rec requires tool use for constraints but does not counterfactually isolate necessity of retrieve vs repair.

---

## 9. Recommended paper story (final)

**Figure 1.** Trajectory where endpoint TV/diversity passes but N2 fails (never retrieves on F1).  
**Figure 2.** Construct pipeline + A0–A4.  
**Figure 3.** Capability fingerprints + endpoint-blindness heatmap.  
**Figure 4.** NADM lifts MS/NA vs Unconstrained / Prompt-scaffold / Always-Repair (PCN-like).  

**Tables:** competitor matrix; datasets/rankers; primary N2/N3/N4; generalization; method ablations.

**Abstract formula:** problem (endpoint ≠ trust) → benchmark (matched necessities) → finding (systematic N2 failure; model-dependent N3/N4) → method (NADM) → trust object (Capability Certificate) → result (process + constraint gains without utility collapse).

---

## 10. Implementation priority for C2 (no LLM circus)

1. Define A4-safe feature vector from existing construct metadata (already audited).  
2. Train NADM as logistic / small GBDT on matched labels **with group leakage checks** (same spirit as A4).  
3. Freeze thresholds on held-out scenario bases.  
4. Run method cells only on **already validated** construct corpora (no new construct invention).  
5. Baselines: Unconstrained LLM; I3 prompt-only scaffold; Always-Repair (PCN-like); Oracle-gated upper bound (for calibration, not claimed deployable).  
6. Report MS, NA, futile retrieval, endpoint constraint, utility, certificate completeness.

---

## 11. Honesty clause (do not overclaim)

- Literature evolves weekly; re-check τ-Rec / PCN-Rec / FeasiGen versions before camera-ready.  
- “No reject possible” is impossible; this plan minimizes *foreseeable* RecSys rejects.  
- C2 results do not exist until method experiments run.  
- Keep scope: two local LLMs + validated constraint families unless expanded.

---

## 12. Advisor one-pager (pasteable)

We completed a fresh literature pass across agentic RecSys benchmarks (AgentRecBench, τ-Rec, RecBench+, InteRecAgent), constrained/trust systems (PCN-Rec, MATCHA), fairness RecLLM (FaiRLLM, SPRec, FACTER), and process-agent evaluation (TRAJECT, AgentProcessBench, corrupt-success, FeasiGen).

**Gap:** nobody jointly offers leakage-audited matched necessities for retrieve/verify/report in constrained recommendation *and* a method that improves those capabilities without oracle labels.

**Paper:** (1) AgentFairBench protocol + endpoint blindness evidence; (2) Necessity-Aware Decision Module that enforces required capabilities; (3) Capability Certificates as the trust interface.

This directly answers your request for a novel agentic/decision strategy to reduce bias and increase trustability—by making constraint success *process-certified*, not merely endpoint-pretty.
