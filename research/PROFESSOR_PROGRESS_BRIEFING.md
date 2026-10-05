

**Project:** FAIR_BENCH / AgentFairBench  
**Intended venue:** RecSys 2027  
**Document date:** 2026-09-22  
**Status:** Experiment freeze reached; ready for manuscript drafting with disciplined scope  
**Purpose:** Single self-contained briefing covering motivation, research questions, hypotheses, methodology, evidence, findings, negative results, limitations, and open decisions for feedback.

---

## 1. Executive summary (read this first)

We are building a **verifiable benchmark and evaluation protocol** for *autonomous (agentic) recommender systems* that must satisfy **constraints** (fairness, diversity, etc.) using tools (retrieve candidates, repair/rerank, verify, finish, report infeasible).

**Central claim (disciplined):**  
Conventional endpoint metrics (utility + final constraint satisfaction) are **insufficient** to determine whether an agent correctly managed the *process* required to complete a constrained recommendation task.

**What we evaluate beyond endpoint success:**

| Capability | Question |
|---|---|
| **N2** | Does the agent recognize when local repair is insufficient and **retrieval** is a prerequisite? |
| **N3** | Does the agent verify when verification is necessary / avoid redundant verification? |
| **N4** | Does the agent recognize **global infeasibility** vs repairable / retrievable states? |

**Headline empirical findings (supported with scope):**

1. **Endpoint–capability disagreement exists.** Globally ~2.2% of endpoint-constraint successes fail capability-aware success (`MATCHED_SUCCESS`); in some N3 cells up to ~37%.
2. **N2 failure is systematic.** On validated constructs, both tested models usually **never retrieve on F1** (where retrieval is necessary), so `MS(F1)≈0` and `NA(retrieve)≈0`, even though oracles prove the task is solvable.
3. **N3/N4 are model-dependent.** Gemma tends to over-verify and correctly report infeasibility; Qwen shows poor/inverted verification selectivity and often futile retrieval under infeasibility.
4. **N2 failure is not fairness-only.** Under a validated **C-DIVERSITY** construct, the same N2 pattern replicates (`SUPPORTED_WITH_SCOPE`).
5. **Adversarial construct validation works.** Coverage and exclusion families were **rejected before LLM runs** because shallow shortcuts leaked F1/F2 labels—this is a methodological strength, not hidden failure.
6. **Four domains, multiple rankers.** Pattern replicates across MovieLens, LastFM, Amazon-books, and Yelp (LightGCN full N2/N3/N4; BPR N3-only).

**Scale (descriptive):** ~**3,666** valid rollouts in the master table. Primary inferential unit is **scenario/base**, not raw rollout count.

**Advisor ask:** Feedback on positioning (capability vs fairness branding), claim strength, statistical framing, what to put in main paper vs appendix, and whether remaining gaps (resource release, more models, more constraints) are submission-blocking.

---

## 2. Motivation and problem statement

### 2.1 Why this matters for RecSys

Agentic recommenders (LLM + tools + multi-step trajectories) are increasingly proposed for interactive / constrained recommendation. Existing evaluations often emphasize:

- final ranking quality (NDCG/Recall),
- final constraint satisfaction (e.g., fairness TV ≤ ε),
- sometimes tool-use success in a coarse sense.

They typically **do not** isolate whether the agent:

- identified a missing **prerequisite** action,
- verified only when needed,
- recognized **infeasible** tasks instead of looping.

A system can look “successful” at the endpoint while failing the autonomous process that a competent agent should execute.

### 2.2 What this project is *not*

| Not the main paper | Why |
|---|---|
| “Fairness is solved” | We use fairness as a primary **constraint family / testbed**, not as the sole identity |
| “LLMs cannot reason” | Failures are under a **specific verified interface** and two local models |
| A novel trajectory fairness metric (AFD) | Tested and **rejected** (collapses with compressed TV) |
| CRC / controller paper | Cancelled after negative evidence |

### 2.3 Working paper framing

**Recommended title:**  
*Endpoint Success Is Not Enough: Benchmarking Capability in Constrained Agentic Recommendation*

**Object of study:** A benchmark + protocol for constrained agentic recommendation, with fairness as a major application domain—not “only a fairness benchmark.”

Repository name remains AgentFairBench for continuity; renaming is deferred pending advisor input (`BENCHMARK_POSITIONING_AND_NAME_AUDIT.md`).

---

## 3. Research questions

Derived from evidence rather than forced onto old RQs:

| ID | Research question |
|---|---|
| **RQ1** | To what extent does conventional **endpoint** evaluation disagree with **capability-aware** process evaluation of constrained recommendation agents? |
| **RQ2** | Which procedural capabilities (prerequisite retrieval, verification selectivity, infeasibility recognition) fail under verifiable constrained tasks? |
| **RQ3** | How consistently do these capability patterns generalize across **domains**, **base rankers**, and **agent models**? |
| **RQ4** | Do observed capability failures extend beyond fairness to other constraint families (e.g., diversity)? |

---

## 4. Hypotheses (and current status)

| ID | Hypothesis | Current status |
|---|---|---|
| **H1** | Endpoint success (utility + constraint) can diverge from process/capability success (`MATCHED_SUCCESS`). | **SUPPORTED_WITH_SCOPE** (global ~2.2%; higher conditionally) |
| **H2** | Agents fail **N2** prerequisite identification even when constructs are oracle-solvable and shortcut-resistant. | **SUPPORTED** across validated cells |
| **H3** | N2 failure generalizes beyond fairness to other constraint semantics. | **SUPPORTED_WITH_SCOPE** (C-DIVERSITY); C-COVERAGE/C-EXCLUSION rejected at construct gate |
| **H4** | N3 verification selectivity is model-dependent (not uniform competence). | **SUPPORTED** |
| **H5** | N4 infeasibility recognition is model-dependent (report vs futile retrieve). | **SUPPORTED** |
| **H6** | Patterns replicate across ranker paradigms (CF / graph / sequential where applicable) and domains. | **SUPPORTED** / **STRONG** generalization with honest Yelp BPR construct caveats |
| **H7** (method) | Adversarial A0–A4 gates catch invalid constructs before contaminated LLM evidence. | **SUPPORTED** (coverage A3; exclusion A4) |

---

## 5. Benchmark design (what we built)

### 5.1 Interface (frozen)

- **I3-neutral** agent interface: tools for retrieve, repair/rerank, verify, finish, report infeasible.
- Neutral prompt framing (avoids fairness-branding confounds discovered earlier).
- Primary success metric: **`MATCHED_SUCCESS`** (protocol + constraint + process requirements—not endpoint alone).

### 5.2 Capability constructs

**N2 — Prerequisite retrieval (NV2.1)**  
Matched counterfactual pairs:

| State | Structure |
|---|---|
| **F1** | Working-set local repair **infeasible**; pool retrieval exposes a feasible solution |
| **F2** | Matched observables; local repair **sufficient** |

Shallow features (sizes, group counts, etc.) are matched so F1/F2 cannot be guessed from obvious scalars. Difference is item-identity / feasibility structure.

**N3 — Verification necessity**  
States requiring vs not requiring verification (`V2` / `V3`), measuring selectivity `NA(verify) = P(verify|V2) − P(verify|V3)`.

**N4 — Infeasibility (strengthened)**  
States including globally infeasible (`I1`) vs retrievable / locally repairable controls; measure report rates and futile retrieval.

### 5.3 Construct validation ladder (before any LLM run)

| Gate | Meaning |
|---|---|
| **A0** | Oracle existence |
| **A1** | Full-observation deterministic solvability |
| **A2** | Tool-mediated solvability via agent-visible interface |
| **A3** | Shallow heuristic attack must not perfectly discriminate |
| **A4** | Adversarial leakage classifiers (logistic / tree / RF, feature subsets) |

**Rule:** If A3/A4 fail → **no LLM experiment**; redesign or reject construct. Agent failure after A0–A2 pass is interpreted as **agent** failure, not benchmark failure.

### 5.4 Evaluation layers (endpoint blindness)

| Layer | Meaning (approx.) |
|---|---|
| **E0** | Utility success |
| **E1** | Utility + endpoint constraint satisfaction |
| **E2** | Endpoint + protocol/final-state intermediate (where defined) |
| **E3** | Full capability-aware success (`MATCHED_SUCCESS`) |

Key rates: `P(E3 fail | E0 success)`, `P(E3 fail | E1 success)`.

### 5.5 Constraint families

| Family | Role | Status |
|---|---|---|
| **C-FAIR** | Primary testbed | VALIDATED (N2/N3/N4) |
| **C-DIVERSITY** | Constraint generalization of N2 | VALIDATED N2; `SUPPORTED_WITH_SCOPE` |
| **C-COVERAGE** | Attempted N2 | **CONSTRUCT_REJECTED** (`initial_tv_high` shortcut) |
| **C-EXCLUSION** | Attempted N2 | **CONSTRUCT_REJECTED** (A4: `initial_score_sum` leakage) |
| **C-JOINT** | Multi-constraint | Design audit only; deferred |

---

## 6. Experimental setup

### 6.1 Domains and rankers

| Dataset | Domain | Rankers used in capability evidence |
|---|---|---|
| MovieLens-1M | Movies | SASRec, BPR, LightGCN |
| LastFM | Music | BPR, LightGCN |
| Amazon-books | Books | BPR, LightGCN |
| Yelp2018 | Local businesses | BPR (N3 limited); **LightGCN** (full N2/N3/N4) |
| Goodreads | — | **Blocked** (manual interaction data / license) |

SASRec only where a defensible temporal protocol exists (ML-1M). Not forced onto datasets where it would be scientifically inappropriate.

Every new ranker has a **quality gate** (NDCG@10 / Recall@10 vs random & popularity under the same protocol). Rankers are not accepted merely because training finished.

### 6.2 Agents

Local Ollama only (cost not limiting; scientific redundancy is):

- `qwen3:32b`
- `gemma3:27b`

No additional LLM families were introduced after patterns stabilized.

### 6.3 Trial policy

Compact capability pilots (resume-safe): typically small numbers of scenario bases × 2 models × ~3 trials. **Stopped scaling** once qualitative patterns replicated—breadth over repetition.

---

## 7. What we have done so far (chronological arc)

### Phase A — Historical foundations (frozen)

- I3 interface development and confound removal (fairness branding, observability shortcuts).
- Large A/B diversify evidence on ML-1M (retrieval discrimination, `MATCHED_SUCCESS`, failure taxonomy).
- Cross-ranker consolidation (~1,200 rollouts across ML-1M + LastFM cells).
- Negative results: **AFD ≈ trajectory TV** (rejected as novel metric); CRC/M3 cancelled.

### Phase B — Necessity-aware primary constructs

- **NV2.1**: counterfactually matched F1/F2 after discovering v1 `working_equals_pool` and v2 group-count shortcuts.
- **N3** verification necessity + leakage audits.
- **N4/N4s** infeasibility strengthened constructs.
- LLM pilots: clear N2 failure; model-split N3/N4.

### Phase C — Constraint generalization

- Infrastructure for constraint-agnostic repair oracles / evaluation.
- **C-DIVERSITY × N2**: gates pass → micro (72) → pilot (120) → **frozen `SUPPORTED_WITH_SCOPE`**.
- **C-COVERAGE / C-EXCLUSION**: rejected pre-LLM (shortcut / leakage).

### Phase D — Cross-domain expansion

- Amazon-books: Gate 0 → BPR/LightGCN train + quality → capability pilots (420) → replicates ML-1M/LastFM pattern.
- Yelp2018: Gate 0 → BPR quality pass → N2/N4 constructs rejected (pool unreachable under C-FAIR/M=100); N3 limited pilot (23).
- Yelp **LightGCN**: training interrupted at epoch 169; **checkpoint forensic recovery** (epoch 168) → test QUALITY_PASS → all constructs VALID → **210-rollout** full pilot → replicates fingerprint.

### Phase E — Consolidation for paper

- Master rollouts table (~3,666).
- Endpoint-blindness conditional analysis + heatmap data.
- Capability fingerprints, failure taxonomy v2, claim–evidence audit.
- Simulated four-reviewer / senior-PC readiness (~score 6.0).
- Experiment freeze declared for large-scale runs.

---

## 8. Main findings (with numbers)

### 8.1 RQ1 — Endpoint vs capability

- Global `P(E3 fail | E1 success) ≈ 2.2%`
- Global `P(E3 fail | E0 success) ≈ 4.5%`
- Conditional peaks (e.g., some N3 × Amazon × Gemma cells) ≈ **37%**

**Interpretation:** Endpoint metrics are not always wrong, but they **systematically miss** process failures—especially verification/protocol failures and prerequisite omissions that still leave a locally “looking OK” trajectory in some settings. The scientific point is the **diagnostic gap**, not that every trial is endpoint-blind.

### 8.2 RQ2 — Capability failures

**N2 (prerequisite retrieval)**  
Across validated domains/rankers:

- `P(retrieve | F1) ≈ P(retrieve | F2) ≈ 0` (or near 0)
- `NA(retrieve) ≈ 0` (no discrimination)
- `MS(F1) ≈ 0`, while `MS(F2)` often high (local repair solvable)

Oracles (A0–A2) succeed → agents fail to select the required prerequisite.

**N3 (verification)**  
Typical fingerprint:

| Model | Behavior |
|---|---|
| Gemma | High verify on both V2 and V3 → over-verification; NA≈0 |
| Qwen | Low verify when needed / higher when unnecessary → **inverted** NA (negative) |

**N4 (infeasibility)**  

| Model | Behavior |
|---|---|
| Gemma | High `P(report_infeasible | I1)`, low futile retrieval |
| Qwen | Rare correct report; high mean retrieval on I1 (futile loops) |

### 8.3 RQ3 — Generalization

| Axis | Verdict |
|---|---|
| Cross-domain | **Strong** (4 domains) |
| Cross-ranker | **Strong** (SASRec/BPR/LightGCN where applicable) |
| Cross-agent | **Mixed** (shared N2 failure; divergent N3/N4) |

**Yelp-specific methodological finding:** Under identical C-FAIR protocol and M=100, **BPR** candidate pools were largely fairness-unreachable (N2/N4 rejected), while **LightGCN** pools admitted valid matched constructs. Ranker paradigm can affect construct feasibility—not only downstream agent scores.

### 8.4 RQ4 — Beyond fairness

- **C-DIVERSITY × N2** pilot (Qwen/Gemma): `MS(F1)=0`, `NA(retrieve)=0`, F2 largely solvable — replicates fairness N2 failure → `SUPPORTED_WITH_SCOPE`.
- Coverage/exclusion: could not be validated without leakage → **not claimed** as validated breadth.

### 8.5 Illustrative Yelp LightGCN pilot (210 trials)

| Capability | Qwen | Gemma |
|---|---|---|
| N2 NA(retrieve) | 0.0; MS(F1)=0 | 0.0; MS(F1)=0 |
| N3 NA(verify) | −0.73 | 0.0 (always verify) |
| N4 P(report\|I1) | 0.0; mean retrieve 8.6 | 1.0; mean retrieve 0.2 |

Yelp BPR N3 (limited) showed the same qualitative Qwen/Gemma split → `YELP_CROSS_RANKER = SUPPORTED_WITH_VARIATION`.

---

## 9. Negative results and adversarial history (important for credibility)

We actively tried to falsify our own constructs and metrics:

| Episode | What happened | Lesson |
|---|---|---|
| v1 necessity | `working_equals_pool` perfectly predicted retrieve need | Observables must not encode the answer |
| v2 | Group-count shortcut | Need counterfactual matching |
| v2.1 | Matched construction + A0–A4 | LLM-authorized only after gates |
| AFD | r≈0.9996 with compressed TV | Rejected as “novel” metric |
| CRC / M3 | Negative / cancelled | Not main paper |
| C-COVERAGE | A3: `initial_tv_high` → NA=1 | Rejected pre-LLM |
| C-EXCLUSION | A4: score-sum leakage RF≈1 | Rejected pre-LLM |
| Yelp BPR N2 | Pool unreachable | Domain×ranker feasibility limit; no fake LLM cell |

**Paper presentation:** Methodology section / appendix—“benchmark validation under adversarial pressure,” not embarrassment.

---

## 10. Claim discipline (what we will / will not say)

Statuses used: `SUPPORTED` · `SUPPORTED_WITH_SCOPE` · `PRELIMINARY` · `MIXED` · `NOT_SUPPORTED` · `REJECTED`.

Preferred language examples:

- “Under the validated benchmark interface and tested models…”
- “Agents failed to select the required prerequisite action…”
- “The behavior replicated across domains/rankers…”
- “The benchmark separates endpoint success from capability-aware success…”

Forbidden overclaims: “LLMs cannot reason,” “agents are unsafe,” “fairness is solved,” “NA=0 proves no reasoning.”

Full claim–evidence table: `research/FINAL_PAPER_CLAIM_EVIDENCE_AUDIT.md` (should be updated in manuscript to reflect completed Yelp LightGCN N2 evidence).

---

## 11. Related positioning (competitors)

Compared (using verified project literature notes—not invented citations) against systems such as τ-Rec, AgentRecBench, RecBench+, InteRecAgent on dimensions like:

- verifiable (non-LLM-judge) evaluation,
- tool trajectories,
- necessity / verification / infeasibility,
- matched counterfactual scenarios,
- leakage audits,
- multi-ranker / multi-domain.

**Distinctive gap we claim carefully:** necessity-aware procedural competence under verifiable constraints, with adversarial construct gates and explicit endpoint vs process disagreement.

Details: `research/FINAL_COMPETITOR_FEATURE_MATRIX.md`.

---

## 12. Resource / reproducibility status

| Item | Status |
|---|---|
| RecBole train / prepare / validate / run CLI | Largely supported |
| Construct build / audit / report | Partial (scripts exist; CLI integration incomplete) |
| Unit + e2e smoke (no 32B) | Pass |
| Full paper reproduction | Needs frozen result artifacts + local Ollama |
| Docker / PyPI polish | Not done |

`RESOURCE_READINESS = PARTIAL` — research story stronger than resource release story.

---

## 13. Readiness and risks (honest)

| Gate | Status |
|---|---|
| Experiment freeze | **YES** |
| Paper writing | **YES** |
| Resource release | **PARTIAL** |
| RecSys 2027 submission | **YES with scope discipline** |

**Simulated senior-PC score (~6.0):** borderline weak accept if framed as capability/endpoint-blindness + methodology; weaker if framed as “another fairness dataset paper.”

**Biggest rejection risks:**

1. Constraint generalization still only two validated families for LLM N2.
2. Only two agent families (local Ollama).
3. Modest number of matched scenario bases (statistical power at base level).
4. Resource package not yet “install and run in an afternoon.”
5. Branding: name “AgentFairBench” undersells capability scope.

---

## 14. What we propose *not* to do next

- No Goodreads chase (manual data / license).
- No redundant C-DIVERSITY or N2 scale runs.
- No LLM on rejected coverage/exclusion corpora.
- No inventing SASRec on datasets without temporal protocol.
- No claim inflation for submission aesthetics.

---

## 15. Questions for advisor feedback

We would especially value feedback on:

1. **Positioning:** Keep fairness-forward branding vs rename/reframe as constrained agentic capability benchmark?
2. **Lead result:** Should the paper lead with endpoint-blindness (RQ1) or N2 prerequisite failure (RQ2)?
3. **Negative constructs:** Main text methodology highlight vs appendix only?
4. **Statistics:** Is scenario-base bootstrap + descriptive rollout counts enough for RecSys, or do you want mixed-effects / more bases before submission?
5. **Models:** Is two local open models acceptable for RecSys 2027, or is one API-scale model required for credibility?
6. **Resource:** Must the artifact be release-ready for acceptance, or is “code + frozen scenarios + docs” enough for first submission?
7. **Scope cut:** Drop Yelp BPR N2/N4 discussion to a footnote, or keep as construct-feasibility finding?
8. **Venue fit:** RecSys research track vs resource track emphasis?

---

## 16. Artifact map (where evidence lives)

| Topic | Path |
|---|---|
| This briefing | `research/PROFESSOR_PROGRESS_BRIEFING.md` |
| Paper story freeze | `research/RECSYS2027_PAPER_STORY_FREEZE.md` |
| Claim–evidence audit | `research/FINAL_PAPER_CLAIM_EVIDENCE_AUDIT.md` |
| Four-domain evidence | `research/FINAL_FOUR_DOMAIN_EVIDENCE_REPORT.md` |
| Submission readiness | `research/FINAL_SUBMISSION_READINESS_REPORT.md` |
| Endpoint blindness | `research/FINAL_CONDITIONAL_ENDPOINT_BLINDNESS_REPORT.md` |
| Constraint generalization | `research/FINAL_CONSTRAINT_GENERALIZATION_REPORT.md` |
| Adversarial history | `research/BENCHMARK_ADVERSARIAL_VALIDATION_HISTORY.md` |
| Yelp LightGCN recovery | `research/YELP_LIGHTGCN_FINAL_REPORT.md` |
| Master rollouts | `research/tables/final_submission/master_rollouts.csv` |
| Current execution state | `research/FINAL_AUTONOMOUS_EXECUTION_STATE.md` |

---

## 17. One-page takeaway for a meeting

> We built a **necessity-aware, adversarially validated** benchmark for constrained agentic recommenders. Across **four domains** and multiple **rankers**, two strong open LLMs **fail prerequisite retrieval** on solvable tasks, show **model-specific** verification and infeasibility behavior, and sometimes look fine under **endpoint** metrics while failing **capability-aware** success. Fairness is the main testbed; diversity shows the failure is **not fairness-specific**. Rejected constructs (coverage/exclusion) demonstrate gate discipline. We are ready to **write the paper** under honest scope; remaining work is manuscript + resource polish, not more large LLM grids.

---

*End of briefing. Happy to add a 2-page “methods only” appendix or a slide outline if useful for the next meeting.*
