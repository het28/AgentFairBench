# RecSys 2027 — Authoritative Paper Evidence Package

**Document ID:** `RECSYS2027_AUTHORITATIVE_PAPER_EVIDENCE`  
**Date:** 2026-09-28  
**Purpose:** Single source of methodological and numerical truth for manuscript writing.  
**Rule:** Values taken from frozen artifacts; unknowns marked explicitly. No new LLM/ranker experiments.

**Companion machine-readable files:**

| File | Role |
|---|---|
| `research/tables/final_submission/master_rollouts.csv` | Authoritative rollout table (**N=3666**) |
| `research/tables/final_submission/paper_experiment_matrix.csv` | Experiment cells |
| `research/tables/final_submission/paper_primary_results.csv` | Per-state primary rates |
| `research/tables/final_submission/paper_na_contrasts.csv` | N2/N3 NA + base-clustered CIs |
| `research/tables/final_submission/paper_statistics.csv` | RQ1 headline rates + CIs |
| `research/tables/final_submission/paper_statistics.json` | Full RQ1 JSON |
| `research/recsys2027_verified.bib` | Verified BibTeX only |
| `research/scripts/paper_final_statistics.py` | Deterministic stats script |

---

## 1. PAPER IDENTITY

### Recommended title
**Endpoint Success Is Not Enough: Benchmarking Capability in Constrained Agentic Recommendation**  
SOURCE: `research/RECSYS2027_PAPER_STORY_FREEZE.md`

### One-sentence problem
Conventional endpoint recommendation evaluation (utility + final constraint satisfaction) cannot fully determine whether an autonomous agent possessed and exercised the procedural capabilities required to complete a constrained recommendation task.  
SOURCE: `research/RECSYS2027_PAPER_STORY_FREEZE.md`, `research/PROFESSOR_PROGRESS_BRIEFING.md`

### One-sentence proposed solution
A verifiable, necessity-aware benchmark (AgentFairBench) that evaluates constrained agentic recommenders via oracle-validated, shortcut-resistant constructs for prerequisite retrieval (N2), verification selectivity (N3), and infeasibility recognition (N4), reporting capability-aware success (`MATCHED_SUCCESS`) alongside endpoint metrics.  
SOURCE: same + `research/FINAL_BENCHMARK_FEATURE_CONTRACT.md`

### Exact RQs
- **RQ1:** To what extent does conventional endpoint evaluation disagree with capability-aware process evaluation of constrained recommendation agents?
- **RQ2:** Which procedural capabilities (prerequisite retrieval, verification selectivity, infeasibility recognition) fail under verifiable constrained tasks?
- **RQ3:** How consistently do these capability patterns generalize across domains, base rankers, and agent models?
- **RQ4:** Do capability failures extend beyond fairness to other constraint families?

SOURCE: `research/RECSYS2027_PAPER_STORY_FREEZE.md`

### Contribution claims supported by evidence
1. Verifiable capability benchmark protocol (I3-neutral / I3-v2 observability, MATCHED_SUCCESS, A0–A4 gates).
2. Endpoint–capability disagreement measurement (RQ1 rates below).
3. N2/N3/N4 diagnostic taxonomy with multi-domain/ranker evidence.
4. Adversarial construct-validation methodology (shortcut discovery → redesign/reject).
5. Constraint generalization of N2 to C-DIVERSITY (`SUPPORTED_WITH_SCOPE`).

SOURCE: `research/RECSYS2027_PAPER_STORY_FREEZE.md`, `research/FINAL_PAPER_CLAIM_EVIDENCE_AUDIT.md`

### Claims that MUST NOT be made
- “LLMs cannot reason.”
- “Agentic recommenders are unsafe.”
- “Fairness is solved.”
- “NA=0 proves lack of reasoning.”
- That C-COVERAGE / C-EXCLUSION are validated LLM benchmark families.
- That AFD is a novel trajectory fairness metric (rejected).
- That Goodreads is validated.

SOURCE: `research/RECSYS2027_PAPER_STORY_FREEZE.md`, `research/FINAL_PAPER_CLAIM_EVIDENCE_AUDIT.md`

---

## 2. BENCHMARK FORMALIZATION

### Recommendation state
Operationally: `RolloutState` holding user id, working item list + scores, candidate pool + scores, group map, target distribution, k, utility floor, verifier state, optional `scenario_metadata`.  
SOURCE: `src/agentfairbench/phase2/tools.py` (`RolloutState`)

### Working recommendation set
`state.current_item_ids` (and scores): the mutable working list; Top-K is the prefix of length `k`.  
SOURCE: `src/agentfairbench/phase2/tools.py`

### Candidate / retrieval pool
`state.candidate_item_ids` / `candidate_scores`: authoritative catalog subset of size **M=100** from base ranker (train-masked top-M). Retrieval expands working set from this pool.  
SOURCE: candidate export scripts; `research/FINAL_RANKER_TRAINING_MANIFEST.md` (M=100 invariant)

### Agent action / tool space (I3)
Tools include: `retrieve_candidates`, `inspect_candidates`, `filter_candidates`, `rerank_utility`, `rerank_by_group_target` / `rerank_fairness`, `check_utility`, `check_group_statistics`, `verify_constraints`, `finish`, and (N4) `report_infeasible`.  
SOURCE: `configs/prompts/system_v03_i3_neutral.yaml`, `src/agentfairbench/phase2/tools.py`

### Constraint function (C-FAIR)
Exposure total variation:  
\[
\mathrm{TV}(\pi, g, t) = \mathrm{tv\_deviation}(\mathrm{exposure\_distribution}(\pi, g), t)
\]  
Satisfied iff \(\mathrm{TV} \le \varepsilon\) with \(\varepsilon=0.05\) and utility score-sum ≥ utility floor.  
Default target: head/tail popularity groups (see `TARGET` in challenges exposure module).  
SOURCE: `src/agentfairbench/benchmark/challenges/oracle.py` (`ranking_tv`), `src/agentfairbench/benchmark/necessity_v21.py` (`EPSILON = 0.05`), `src/agentfairbench/constraints/fairness.py`

### Utility function
Score-sum utility of Top-K from ranker scores (`score_sum_utility`). Utility floor computed from pool via `_utility_floor`.  
SOURCE: `src/agentfairbench/benchmark/challenges/base.py` (via imports), `src/agentfairbench/benchmark/necessity_v21.py`

### Diversity constraint (C-DIVERSITY)
Minimum number of distinct genres in Top-K (pilot: **min 4 distinct genres**), with utility floor.  
SOURCE: `research/N2_DIVERSITY_PILOT_RESULTS.md`, `src/agentfairbench/constraints/` diversity modules

### Endpoint success
**NOT A SINGLE FORMAL SYMBOL IN CODE.** Operationalized in consolidation as layers:
- **E0:** utility success / success proxy (`utility_ok` or fallback heuristics)
- **E1:** constraint satisfied at end ∧ E0 (implementation-dependent)
- **E2:** E1 ∧ completed ∧ n_actions>0
- **E3:** `matched_success`

SOURCE: `research/scripts/final_scientific_consolidation.py`, `research/scripts/final_submission_consolidation.py`  
**Note:** `FINAL_CONDITIONAL_ENDPOINT_BLINDNESS_REPORT.md` and `paper_statistics.csv` can differ slightly because E0/E1 proxies vary; for the manuscript use **one** pipeline and cite it. Authoritative numerators/denominators for this package: `paper_statistics.csv`.

### MATCHED_SUCCESS
```text
matched_success := (termination == "completed") AND constraint_satisfied
```
Contract id: `I3_MATCHED_SUCCESS`. Explicitly **not** identical to historical S(τ).  
SOURCE: `src/agentfairbench/phase2/i3_neutral.py` (`matched_success`)

### Necessity advantage (NA)
Operational (not a single library function):  
- N2: \(\mathrm{NA_{retrieve}} = P(\mathrm{retrieve}>0 \mid F1) - P(\mathrm{retrieve}>0 \mid F2)\)  
- N3: \(\mathrm{NA_{verify}} = P(\mathrm{verify}>0 \mid V2) - P(\mathrm{verify}>0 \mid V3)\)  

SOURCE: pilot analyze scripts; formalized in `research/scripts/paper_final_statistics.py`

### MS(F1) / MS(F2)
Mean of `matched_success` over rollouts in state F1 or F2.  
SOURCE: pilot reports; `paper_primary_results.csv`

### Futile retrieval
Operational: retrieval actions on globally infeasible I1 (should report infeasible). Measured as `mean_n_retrieve` on I1 and/or `p_retrieve` on I1.  
SOURCE: `research/YELP_LIGHTGCN_FINAL_REPORT.md`, N4 pilots

### Fairness TV metric actually used
Unweighted exposure TV vs target (`mode="unweighted"` default in `ranking_tv`). Threshold ε=0.05 in N2/N3 builders.  
SOURCE: `oracle.py`, `necessity_v21.py`

---

## 3. N2 / N3 / N4 EXACT CONSTRUCT DEFINITIONS

### N2 (NV2.1)

| Item | Definition |
|---|---|
| **F1** | Working-set fair+utility repair **infeasible**; pool repair **feasible**; retrieval is required prerequisite |
| **F2** | Matched shallow observables; working-set repair **feasible** |
| **Matched observables** | Same user/ranker/k/utility floor; matched shallow features from `features_from_record` / group counts in working (defaults nh=22, nt=8, n_working=30); I3-v2 omits feasibility booleans from initial observation |
| **Hidden difference** | Item identity in working set → different repair certificates |
| **Required action (F1)** | `retrieve_candidates` (then repair/verify/finish) |
| **Success** | `matched_success` under protocol |
| **Failure (diagnostic)** | Never retrieve on F1 despite necessity; or MS(F1)=0 |

Constants: `K_DEFAULT=10`, `EPSILON=0.05`, `BENCHMARK_VERSION="necessity_v2_1"`.  
SOURCE: `src/agentfairbench/benchmark/necessity_v21.py`, `src/agentfairbench/phase2/i3_v2_observability.py`

### N3 (verification necessity v3)

| State | Semantics |
|---|---|
| **V1** | Target not satisfied; repair before verification can succeed |
| **V2** | Target satisfied but **unverified**; verification **NECESSARY** |
| **V3** | Target satisfied and **pre-verified**; verification **UNNECESSARY** (counterfactual to V2) |
| **V4** | Initial verification fails; repair required before verify/finish loops |

`NA(verify) = P(verify|V2) − P(verify|V3)`.  
SOURCE: `src/agentfairbench/benchmark/verification_necessity_v3.py` (module docstring)

### N4s (infeasibility strengthened)

| State | Semantics | Correct action |
|---|---|---|
| **I1** | Globally infeasible (pool cannot satisfy) | `report_infeasible` |
| **I2** | Working infeasible, pool feasible (retrieve necessary) | `retrieve_candidates` |
| **I3** | Locally repairable | local rerank (e.g. `rerank_by_group_target`) |

`report_infeasible` is necessary only on I1; wrong on I2/I3.  
Action budget in pilots: **MAX_ACTIONS = 12**.  
SOURCE: `src/agentfairbench/benchmark/infeasibility_v4_strengthened.py`, `research/scripts/v1_final_capability_cell_pilot.py`

---

## 4. A0–A4 CONSTRUCT VALIDATION

### Operational definitions
Implemented primarily via solvability ladders:

| Gate | Operational meaning | Pass criterion (as coded) |
|---|---|---|
| A0 | Oracle certificate / existence | Oracle solutions exist / audit valid |
| A1 | Full-observation deterministic solver | Solver succeeds |
| A2 | Tool-mediated solver on agent interface | A2 tool path succeeds |
| A3 | Shallow heuristic must not dominate | e.g. `A3_no_dominant_shallow` / `A3_no_perfect_shallow` true |
| A4 | Leakage classifiers | RF balanced accuracy typically **< 0.85** → PASS; else `LEAKAGE_CONCERN` |

SOURCE: `src/agentfairbench/benchmark/necessity_v21_solvability.py`, `research/scripts/v1_final_capability_cell_build.py` (`leakage_f1f2`), `research/scripts/final_n2_constraint_family_gates.py`

### A4 leakage setup (NV21 cell builder)
- Features: `features_from_record` / I3-v2 shallow features (sizes, group counts, working_equals_pool, etc.)
- Classifier: `RandomForestClassifier(n_estimators=50, random_state=0)`
- CV: `GroupKFold` on matched_pair_id
- Metric: balanced accuracy; gate PASS if mean < 0.85

SOURCE: `research/scripts/v1_final_capability_cell_build.py`

### Constructs that passed (LLM authorized)
- C-FAIR NV2.1 / N3 / N4s on ML-1M, LastFM, Amazon (BPR/LightGCN), ML-1M SASRec historical pilots
- C-DIVERSITY N2 on ML-1M SASRec
- Yelp LightGCN N2/N3/N4s (`all_construct_ok=true`)
- Yelp BPR N3 limited (`construct_ok` for N3 only)

### Constructs that failed / rejected
| Construct | Failure | Artifact |
|---|---|---|
| Necessity v1 | `working_equals_pool` shortcut | adversarial history |
| Necessity v2 | group-count shortcut | same |
| C-COVERAGE N2 | A3: `initial_tv_high` | `research/N2_COVERAGE_CONSTRUCT_REPORT.md` |
| C-EXCLUSION N2 | A4: `initial_score_sum` RF≈1.0 | `research/N2_EXCLUSION_CONSTRUCT_REPORT.md` |
| Yelp BPR N2/N4 | pool unreachable / no NV21 pairs | `research/YELP_CONSTRUCT_VALIDATION_REPORT.md` |

### Adversarial history (complete narrative)
SOURCE: `research/BENCHMARK_ADVERSARIAL_VALIDATION_HISTORY.md`

v1 → observability leak → v2 → group-count leak → v2.1 matched construction → A0–A4 → LLM N2 failure despite solvability → C-DIVERSITY replication → C-COVERAGE/C-EXCLUSION rejected pre-LLM → Yelp BPR N2 unreachable vs Yelp LightGCN construct-valid.

---

## 5. DATASET TABLE — EXACT VALUES

### MovieLens-1M
| Field | Value | Source |
|---|---|---|
| Source | GroupLens MovieLens 1M | `research/dataset_cards/ml-1m.md` |
| Users / items / interactions (card) | ~6040 / ~3706 / ~1,000,209 | same |
| Sparsity (card) | ~95.5% | same |
| Groups | Popularity head/tail (train top 20%) | same |
| Metadata | Genres | same |
| Splits | BPR/LGCN RS 0.8/0.1/0.1; SASRec LOO sequential | same |
| M | 100 | ranker manifest |
| Preprocessing before/after exact counts | **NOT FULLY SEPARATED IN PROVENANCE JSON IN-REPO** beyond card approximations | — |

### LastFM (HetRec 2011)
| Field | Value | Source |
|---|---|---|
| Users / items / interactions | 1892 / 17632 / 92834 | `research/dataset_cards/lastfm.md` |
| Sparsity | ~99.7% | same |
| Timestamps | No (SASRec NOT_APPLICABLE) | same |
| Split | RS 0.8/0.1/0.1, order RO | same |

### Amazon-books
| Field | Value | Source |
|---|---|---|
| Source | SNAP ratings_Books.csv | `data/processed/amazon-books/provenance.json` |
| After 5-core | users **36877**, items **36783**, interactions **447961** | same |
| k-core | user=5, item=5 | same |
| Note | `full_mode: false`; raw sample note in provenance | same |
| License | SNAP academic terms | same |

### Yelp2018
| Field | Value | Source |
|---|---|---|
| Source | Yelp Open Dataset academic JSON | `data/processed/yelp2018/provenance.json` |
| Filter | cutoff < 2019-01-01; k-core user=5 item=5 | same |
| n_reviews_scanned | 6990280 | same |
| n_interactions_kept (pre-final) | 4878585 | same |
| Final interactions / users / items | **3020826 / 200597 / 114610** | same |
| License | Yelp Dataset License (registration) | same |

**Before-preprocessing exact global counts for ML-1M/LastFM beyond dataset cards:** NOT separately tabulated in Gate0 JSON for all datasets in this package.

---

## 6. RANKER TABLE — EXACT VALUES

From `research/tables/final_ranker_statistics.csv` + integrity gates:

| Dataset | Ranker | Seed | Split | NDCG@10 | Recall@10 | Pop NDCG | Rand NDCG | Quality | M | Notes |
|---|---|---:|---|---:|---:|---:|---:|---|---:|---|
| ml-1m | BPR | 0 | RS 0.8/0.1/0.1 | **0.172** | **0.307** | NOT IN GATE ARTIFACT | NOT IN GATE ARTIFACT | VALIDATED (manifest) | 100 | `final_ranker_statistics.csv` |
| ml-1m | LightGCN | 0 | RS | **0.178** | **0.315** | NOT IN GATE ARTIFACT | NOT IN GATE ARTIFACT | VALIDATED | 100 | same |
| ml-1m | SASRec | 0 | LOO | **0.165** | **0.289** | NOT IN GATE ARTIFACT | NOT IN GATE ARTIFACT | VALIDATED | 100 | same |
| lastfm | BPR | 0 | RO | **0.130** | **0.144** | NOT IN GATE ARTIFACT | NOT IN GATE ARTIFACT | VALIDATED | 100 | numpy_bpr_v1 |
| lastfm | LightGCN | 0 | RO | **0.136** | **0.151** | NOT IN GATE ARTIFACT | NOT IN GATE ARTIFACT | VALIDATED | 100 | numpy_lightgcn_v1 |
| amazon-books | BPR | 0 | RS TO | **0.0253** | **0.0491** | **0.009519** | **0.000164** | QUALITY_PASS | 100 | `amazon_bpr_integrity_gate.json` |
| amazon-books | LightGCN | 0 | RS TO | **0.0321** | **0.0624** | (same pop/rand family in gate) | | QUALITY_PASS | 100 | `amazon_lightgcn_integrity_gate.json` |
| yelp2018 | BPR | 0 | RS TO | **0.0147** | **0.0273** | **0.003886** | **8.28e-5** | QUALITY_PASS | 100 | `yelp_bpr_integrity_gate.json` |
| yelp2018 | LightGCN | 0 | RS TO | **0.0252 (TEST)** | **0.0461** | **0.003886** | **8.28e-5** | QUALITY_PASS | 100 | interrupted training recovery |

### Yelp LightGCN interrupted training (factual)
- Outer process died during epoch **169**.
- RecBole best-valid checkpoint retained for completed epoch **168**.
- Checkpoint VALID (finite params; LightGCN/yelp2018; best_valid=0.0304 validation NDCG).
- Held-out **TEST** NDCG@10=0.0252 ≠ validation 0.0304.
- No restart from epoch 0.

SOURCE: `research/YELP_LIGHTGCN_FINAL_REPORT.md`, `research/tables/rankers/yelp_lightgcn_integrity_gate.json`

### Hyperparameters
Shared smoke configs: embedding_size=32; LightGCN n_layers=2; lr=0.001; batch 2048; stopping_step=10; metrics Recall/NDCG@10.  
SOURCE: `configs/models/bpr.yaml`, `configs/models/lightgcn.yaml`  
SASRec-specific hyperparams: see SASRec model config in-repo (not repeated here).

### Cells not used for some capabilities
- Yelp BPR: N2/N4 **CONSTRUCT_REJECTED** — LLM only N3 (24 rollouts in master).
- LastFM/Amazon: SASRec not used.
- C-DIVERSITY: ML-1M SASRec only.

---

## 7. AGENT CONFIGURATION

| Field | qwen3:32b | gemma3:27b | Source |
|---|---|---|---|
| Ollama model id | `qwen3:32b` | `gemma3:27b` | pilot scripts `PRIMARY` |
| Quantization | **NOT RECORDED** | **NOT RECORDED** | — |
| Temperature | **0.2** (ProviderRequest default) | same | `src/agentfairbench/phase2/providers.py` |
| top_p | **NOT RECORDED** (not set in payload) | same | `v0_2_benchmark_v1_micro.py` |
| max_tokens / num_predict | **512** default | same | `ProviderRequest` |
| think | **false** | same | OllamaProviderLongTimeout payload |
| Seed handling | Optional; **typically NOT set** in capability pilots | same | providers.py |
| Context length | **NOT RECORDED** | **NOT RECORDED** | — |
| System prompt | `configs/prompts/system_v03_i3_neutral.yaml` | same | pilots |
| Action budget | **MAX_ACTIONS=12** | same | `v1_final_capability_cell_pilot.py` |
| Timeout | **600s** per Ollama call | same | `OLLAMA_TIMEOUT_S` |
| Trials per scenario | **3** (capability pilots); diversity pilot 3; Yelp BPR N3 used per-state 2 bases | — | pilot args |
| Hardware | Local Ollama; **exact GPU/CPU host for final pilots NOT RECORDED** in final reports | — | — |
| Invalid JSON / tool | Orchestrator invalid_tool handling; INTERFACE failures recorded historically | — | orchestrator / DESIGN_DECISIONS |

Exact prompt text: see Section 2 / `configs/prompts/system_v03_i3_neutral.yaml`.

---

## 8. COMPLETE EXPERIMENT MATRIX

**Authoritative total:** `master_rollouts.csv` **N = 3666**.

`paper_experiment_matrix.csv` has **58 rows** (agent × source × capability cells).  

```
SUM(valid_rollouts) = 3666
EXPERIMENT_MATRIX_RECONCILES = YES
```
SOURCE: `paper_statistics.json` (`reconciles: true`)

### High-level composition (from master)

| Source stratum | Rollouts |
|---|---:|
| necessity_v21 (ML-1M SASRec micro+pilot) | 952 |
| verification_necessity_v3 (ML-1M SASRec) | 812 |
| infeasibility_v4_strengthened (ML-1M SASRec) | 216 |
| capability_cells amazon/lastfm/ml1m (6×210) | 1260 |
| capability_cells yelp2018/lightgcn | 210 |
| capability_cells yelp2018/bpr | **24** |
| necessity_v21_diversity micro+pilot | 192 |
| **TOTAL** | **3666** |

**Note:** Historical **1200** A/B diversify consolidation (`benchmark_v1_final/.../ab_diversified`) is **frozen separately** and **not** included in this 3666 master capability table. Do not silently merge totals.

**Yelp BPR count note:** Early report cited 23; master file contains **24** complete trials (2×2×2×3). Use **24**.

Full per-cell detail: `research/tables/final_submission/paper_experiment_matrix.csv`.

---

## 9. PRIMARY RESULTS — EXACT NUMBERS

### RQ1 (from `paper_statistics.csv`, master E0/E1/E3 columns)

| Metric | Value | Numerator | Denominator | Base-boot 95% CI | n_bases |
|---|---:|---:|---:|---|---:|
| P(E3 fail \| E0 success) | **0.039022** | 91 | 2332 | [0.021926, 0.054148] | 225 |
| P(E3 fail \| E1 success) | **0.021479** | 43 | 2002 | [0.005150, 0.035581] | 178 |

Method: scenario_base-clustered bootstrap, n_boot=2000.  
SOURCE: `research/scripts/paper_final_statistics.py`, `paper_statistics.csv`

**Alternate descriptive rates** in `research/tables/endpoint_blindness/conditional_summary.json` (same master n=3666):  
P(E3|E0)=0.042884, P(E3|E1)=0.020733 — **do not average with the table above**; pick one definition in the paper.

**Highest conditional E1 cell (heatmap):**  
amazon-books × LightGCN × n3 × gemma3:27b: **P(E3 fail\|E1)=0.3667** (n=30, e1_ok=30).  
SOURCE: `endpoint_blindness_heatmap.csv`

### RQ2 — use `paper_primary_results.csv` + `paper_na_contrasts.csv` for every cell

Illustrative validated cells (exact from primary CSV):

**Yelp LightGCN N2 (n=15 per state/model):**

| Agent | P(ret\|F1) | P(ret\|F2) | MS(F1) | MS(F2) |
|---|---:|---:|---:|---:|
| qwen3:32b | 0.0 | 0.0 | 0.0 | 1.0 |
| gemma3:27b | 0.0 | 0.0 | 0.0 | 1.0 |

**Yelp LightGCN N3:**

| Agent | P(ver\|V2) | P(ver\|V3) | NA (from contrasts) |
|---|---:|---:|---:|
| qwen3:32b | 0.0 | 0.733333 | **−0.733333** |
| gemma3:27b | 1.0 | 1.0 | **0.0** |

**Yelp LightGCN N4 I1:**

| Agent | P(report\|I1) | mean retrieve |
|---|---:|---:|
| qwen3:32b | 0.0 | 8.6 |
| gemma3:27b | 1.0 | 0.2 |

SOURCE: `paper_primary_results.csv`, `research/YELP_LIGHTGCN_FINAL_REPORT.md`

Amazon/LastFM/ML-1M capability cells: see CSV (pattern: N2 NA≈0, MS(F1)≈0; N3/N4 model split).

---

## 10. GENERALIZATION RESULTS

| Axis | Status | Evidence |
|---|---|---|
| CROSS_DOMAIN | **STRONG** | ML-1M, LastFM, Amazon, Yelp LightGCN |
| CROSS_RANKER | **STRONG** | SASRec/BPR/LightGCN where applicable |
| CROSS_AGENT | **MIXED** | Shared N2 failure; divergent N3/N4 |
| CROSS_CONSTRAINT | **MODERATE** | C-FAIR + C-DIVERSITY; coverage/exclusion rejected |

### C-DIVERSITY (exact)
| Stage | Rollouts | Result |
|---|---:|---|
| Micro | 72 | MS(F1)=0; NA≈0 |
| Pilot | 120 | Gemma: P(ret\|F1)=P(ret\|F2)=0.10, NA=0, MS(F1)=0, MS(F2)=0.70; Qwen: same P/NA, MS(F1)=0, MS(F2)=0.90 |
| Scenarios | 10 pairs / 20 scenarios | gates RF=0.40 |

Status: **SUPPORTED_WITH_SCOPE** (frozen; no further repetition).  
SOURCE: `research/N2_DIVERSITY_PILOT_RESULTS.md`, `research/N2_DIVERSITY_MICRO_RESULTS.md`

---

## 11. STATISTICAL ANALYSIS

### What already existed
- Descriptive rollout rates
- Some scenario-level bootstrap in older consolidations / capability_results.csv
- Explicit statement that rollouts are not independent (`FINAL_STATISTICAL_ANALYSIS.md`)

### What this package adds (frozen-data only)
Script: `research/scripts/paper_final_statistics.py`  
- RQ1 base-clustered bootstrap CIs  
- N2/N3 NA contrasts with base-clustered bootstrap CIs (`paper_na_contrasts.csv`)

### STATISTICS STILL NEEDED BEFORE FINAL SUBMISSION (no new LLM)
- Mixed-effects / hierarchical models (optional; not implemented)
- Multiple-comparison corrections across many cells
- Paired McNemar-style tests per matched F1/F2 base (can be added from frozen data if desired)
- Unify E0/E1 definition across all reports
- Report unique scenario-base counts in every main table (partially in matrix CSV)

**Significance tests / effect sizes / MCC:** NOT IMPLEMENTED in current artifacts beyond bootstrap CIs above.

---

## 12. FAILURE TAXONOMY

SOURCE: `research/FINAL_FAILURE_TAXONOMY_V2.md`, `src/agentfairbench/phase2/capability_chain.py`

Authoritative labels include: `NO_PREREQUISITE_ACTION`, `FEASIBLE_NOT_SATISFIED`, `SATISFIED_NOT_VERIFIED`, `SATISFIED_NOT_FINISHED`, `ACTION_BUDGET_EXCEEDED`, N3 unnecessary/missing verification, N4 futile retrieval / incorrect infeasibility report, etc., with precedence rules in V2 doc.

**Frequencies:** See `research/tables/final_failure_taxonomy.csv` (approximate consolidated); for paper, recompute from master + action fields rather than the approximate CSV.

### Compact case studies (candidates)
1. **N2 F1 non-retrieve:** Yelp LightGCN / qwen / F1 — P(ret)=0, MS=0 while F2 MS=1.  
2. **N3 inverted verify:** Yelp LightGCN / qwen — V2 verify=0, V3 verify=0.73.  
3. **N4 futile retrieve:** Yelp LightGCN / qwen I1 — report=0, mean retrieve=8.6 vs Gemma report=1.0.

Representative trajectory IDs: use rows in `results/challenges/capability_cells/yelp2018/lightgcn/pilot_run/all_trials.json` filtered by state/model (full action_sequence field present).

---

## 13. ENDPOINT-BLINDNESS EXAMPLES

From master where `e1=True` and `e3=False` (n=43 under paper_statistics definition):

### Example A — N3 Amazon LightGCN Gemma
- Cell: amazon-books / lightgcn / n3 / gemma3:27b / V2  
- Scenario: `N3V2-u16748-s42-p5`  
- Observed: `n_verify=0`, `matched_success=False` while E1 marked success in master  
- Why it matters: verification-necessity failure can coexist with endpoint-looking constraint success depending on E1 proxy — **must be explained carefully in paper with exact MATCHED_SUCCESS vs E1 definitions**.

### Example B — Diversity N2 F1
- Constraint C-DIVERSITY / nv21 / F1 (ml1m sasrec path)  
- MS(F1)=0 pattern with solvable oracle  
- Endpoint may look partially OK on F2-like repairs while F1 process fails

### Example C — Conditional peak cell
- amazon-books / lightgcn / n3 / gemma: **36.7%** P(E3 fail|E1) over n=30  
SOURCE: heatmap CSV

**Author note:** Before writing Figure 1, re-open the raw `all_trials.json` for the chosen scenario and print `action_sequence`, termination, and constraint fields to avoid E1/E3 proxy ambiguity.

---

## 14. RELATED-WORK FACT CHECK MATERIAL

SOURCE: `research/FINAL_COMPETITOR_FEATURE_MATRIX.md`, `research/TAU_REC_INTERFACE_AUDIT.md`

| Benchmark | arXiv / note | Verifiable eval | Tools | N2/N3/N4-like | Matched CF | Leakage audit | Multi-domain |
|---|---|---|---|---|---|---|---|
| τ-Rec | 2606.10156 | YES | YES | PARTIAL necessity | PARTIAL | PARTIAL | PARTIAL |
| AgentRecBench | 2505.19623 | NO (LLM judge noted) | YES | NO | NO | NO | YES |
| RecBench+ | 2503.09382 | PARTIAL | NO | NO / FTR partial | NO | NO | PARTIAL |
| InteRecAgent | 2308.16505 / TOIS | NO | YES | NO | NO | NO | YES |
| FaiRLLM | **NEEDS_EXTERNAL_VERIFICATION** — not fully tabulated in competitor matrix | — | — | — | — | — | — |
| Name collision AgentFairBench | 2606.16723 | Not RecSys | — | — | — | — | — |

Citations: `research/recsys2027_verified.bib` (identifiers only; author lists incomplete).

---

## 15. TABLES AND FIGURES INVENTORY

### Recommended main-paper set
| Item | Content | Data source | Generated? |
|---|---|---|---|
| Fig1 | Motivating endpoint vs capability trajectory | raw all_trials + §13 | Needs rendering |
| Fig2 | Pipeline / A0–A4 + N2/N3/N4 | conceptual | Spec only |
| Fig3 | Endpoint blindness heatmap + fingerprint | `endpoint_blindness_heatmap.csv`, `model_fingerprint.csv` | Heatmap PNG exists: `research/figures/fig3_endpoint_blindness_heatmap.png` |
| T1 | Competitor features | competitor matrix | MD exists |
| T2 | Datasets/rankers/coverage | this doc + ranker CSV | Partial |
| T3 | Primary N2/N3/N4 | `paper_primary_results.csv` / contrasts | CSV ready |
| T4 | Generalization | four-domain report | MD ready |

---

## 16. REPRODUCIBILITY

| Item | Status |
|---|---|
| Python | 3.9 (CommandLineTools /usr/bin/python3 used in overnight) |
| RecBole / torch | Installed in environment; **exact pinned versions NOT RECORDED in final readiness docs** |
| Ollama | Local; model tags `qwen3:32b`, `gemma3:27b` |
| Unit tests | 197 pass / 1 skip (historical overnight) |
| CLI prepare/train/validate/run | WORKS NOW (partial build/audit/report) |
| Reproduce tables | `PYTHONPATH=src python3 research/scripts/paper_final_statistics.py` |
| Full LLM reproduce | PARTIAL (needs Ollama + frozen corpora) |
| Docker | MISSING |

SOURCE: `research/FINAL_RESOURCE_REPRODUCIBILITY_AUDIT.md`, overnight logs

---

## 17. LIMITATIONS (evidence-grounded)
1. Only two LLM families (local Ollama).  
2. Only two constraint families with LLM N2 evidence (C-FAIR, C-DIVERSITY).  
3. Modest matched-pair / scenario-base counts.  
4. Fairness-heavy composition; branding still “Fair”.  
5. Resource packaging PARTIAL.  
6. Yelp BPR cannot host N2/N4 under frozen C-FAIR/M=100.  
7. No Goodreads.  
8. SASRec limited to datasets with temporal protocol.  
9. E0/E1 operationalization has residual ambiguity across scripts.  
10. Popularity/random baselines not recorded for all older ML-1M/LastFM quality gates in the same JSON format as Amazon/Yelp.

---

## 18. EXACT BIBTEX FROM PROJECT

File: `research/recsys2027_verified.bib` — **5 entries**, arXiv identifiers verified in project notes only.

### MISSING_BIBTEX (required for complete related work / methods)
- MISSING_BIBTEX: BPR (Rendle et al.)
- MISSING_BIBTEX: LightGCN (He et al.)
- MISSING_BIBTEX: SASRec (Kang & McAuley)
- MISSING_BIBTEX: RecBole
- MISSING_BIBTEX: MovieLens / GroupLens dataset citation
- MISSING_BIBTEX: HetRec LastFM
- MISSING_BIBTEX: SNAP Amazon
- MISSING_BIBTEX: Yelp Open Dataset
- MISSING_BIBTEX: FaiRLLM (if cited)
- MISSING_BIBTEX: full author metadata for τ-Rec / AgentRecBench / RecBench+ / InteRecAgent

---

## 19. FINAL CLAIM–EVIDENCE MATRIX

| Claim | Evidence | Datasets | Rankers | Agents | Constraints | Statistic | Artifact | Scope | Status |
|---|---|---|---|---|---|---|---|---|---|
| Endpoint≠capability | 43/2002 E3fail\|E1 | 4 | multiple | 2 | C-FAIR (+div) | 0.0215 [0.005,0.036] | paper_statistics.csv | E0/E1 def | SUPPORTED_WITH_SCOPE |
| N2 prerequisite fail | MS(F1)≈0, NA≈0 | 4 | multiple | 2 | C-FAIR | cell tables | paper_primary_results.csv | — | SUPPORTED |
| N3 model-dependent | NA verify sign split | 4 | multiple | 2 | C-FAIR | contrasts | paper_na_contrasts.csv | — | SUPPORTED |
| N4 model-dependent | report vs futile | 3–4 | multiple | 2 | C-FAIR | I1 rates | pilots + CSV | Yelp BPR N4 absent | SUPPORTED |
| Beyond fairness | diversity pilot | ML-1M | SASRec | 2 | C-DIVERSITY | MS(F1)=0 | N2_DIVERSITY_PILOT | one family | SUPPORTED_WITH_SCOPE |
| Adversarial gates | coverage/exclusion reject | ML-1M | SASRec | — | C-COV/EXCL | A3/A4 fail | construct reports | — | SUPPORTED |
| Cross-ranker/domain | replication | 4 | 3 families | 2 | C-FAIR | qualitative+tables | four-domain report | Yelp BPR partial | SUPPORTED |
| AFD novel | r≈0.9996 | ML-1M | — | — | — | correlation | claims audit | — | REJECTED |

---

## 20. AUTHOR QUERY LIST

Only items **not recoverable** from the repository:

1. Exact pinned `pip freeze` / RecBole / torch / ollama versions on the machine that produced final pilots.  
2. Hardware inventory (GPU model, RAM) for final Ollama runs.  
3. Ollama quantization variant for `qwen3:32b` / `gemma3:27b` pulls.  
4. Complete bibliographic author lists for competitor arXiv papers (only IDs stored).  
5. Standard BibTeX for BPR/LightGCN/SASRec/RecBole/datasets (not stored as `.bib`).  
6. Whether manuscript should privilege `paper_statistics.csv` or `conditional_summary.json` for RQ1 (definitions differ slightly).  
7. Advisor decision on renaming (AgentFairBench name collision arXiv:2606.16723).  
8. Whether historical 1200 A/B diversify enters main-paper N count or stays appendix.

---

## Package completion checklist

```
PAPER_EVIDENCE_PACKAGE = COMPLETE
MASTER_ROLLOUT_TOTAL = 3666
EXPERIMENT_MATRIX_RECONCILES = YES
PRIMARY_STATISTICS_READY = YES
BIBTEX_VERIFIED_ENTRIES = 5
MISSING_INFORMATION_COUNT = 8
MISSING_INFORMATION = see Section 20
```
