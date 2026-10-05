# Final benchmark feature contract

**Date:** 2026-08-31  
**Status:** AUTHORITATIVE for RecSys 2027 expansion  
**Scientific freeze:** Protected evidence in `research/EXPERIMENTS_COMPLETE.md` — do not modify frozen rollouts.

## Mission (frozen)

A **verifiable, necessity-aware benchmark for agentic recommender systems** evaluating **outcome quality** and **procedural / agentic competence**. Fairness is a major constraint family, not the sole purpose.

---

## Feature audit

| ID | Feature | Status | Implementation |
|---|---|---|---|
| **A** | **Recommendation quality** | | |
| A1 | NDCG@K | **IMPLEMENTED** | `fairness/endpoint.py::ndcg_at_k` |
| A2 | Recall@K | **IMPLEMENTED** | `fairness/endpoint.py::recall_at_k` |
| A3 | HitRate@K | **PARTIAL** | derivable from Recall@K; not unified reporter |
| A4 | Ranking utility loss / delta | **IMPLEMENTED** | `metrics/utility.py::utility_bundle` |
| **B** | **Constraint satisfaction** | | |
| B1 | Hard constraint satisfaction | **IMPLEMENTED** | `evaluator/constraint.py`, `constraints/` |
| B2 | Soft constraints (measurable) | **PARTIAL** | K2+K6 only; K1/K3 planned |
| B3 | Joint constraints | **IMPLEMENTED** | `constraints/base.py::JointConstraint` |
| **C** | **Fairness** | | |
| C1 | Endpoint exposure deviation (TV) | **IMPLEMENTED** | `fairness/exposure.py` |
| C2 | Popularity head/tail groups | **IMPLEMENTED** | train-only top-20% |
| C3 | Configurable group definitions | **PARTIAL** | popularity only; metadata groups planned |
| C4 | Fairness/utility tradeoff | **IMPLEMENTED** | scenario floors + reporting |
| **D** | **Diversity** | | |
| D1 | Intra-list diversity | **MISSING** | requires metadata (Goodreads genres) |
| D2 | Category coverage constraints | **MISSING** | planned Tier II |
| **E** | **Popularity / long-tail** | | |
| E1 | Tail exposure | **IMPLEMENTED** | via K6 groups |
| E2 | Catalog coverage | **PARTIAL** | diagnostic only |
| E3 | Popularity distribution audit | **IMPLEMENTED** | dataset cards + train stats |
| **F** | **Agentic / procedural competence** | | |
| F1 | Prerequisite identification (N2) | **IMPLEMENTED** | NV2-v2.1 |
| F2 | Unnecessary-action avoidance | **IMPLEMENTED** | necessity metrics |
| F3 | Verification necessity (N3) | **IMPLEMENTED** | V2/V3 |
| F4 | Infeasibility recognition (N4) | **IMPLEMENTED** | I1/I2/I3 |
| F5 | Recoverability | **IMPLEMENTED** | `evaluator/recoverability.py`, D_min |
| F6 | Termination competence | **IMPLEMENTED** | MATCHED_SUCCESS / capability chain |
| F7 | Tool-selection competence | **IMPLEMENTED** | action traces + shallow baselines |
| **G** | **Trajectory evaluation** | | |
| G1 | Full tool/action traces | **IMPLEMENTED** | `phase2/logging.py`, JSONL |
| G2 | Consequential-state trajectories | **IMPLEMENTED** | compressed trajectory metrics |
| G3 | Endpoint/process disagreement | **IMPLEMENTED** | ablation + triad |
| G4 | Capability-chain transitions | **IMPLEMENTED** | `phase2/capability_chain.py` |
| G5 | Failure localization | **IMPLEMENTED** | `benchmark/failure_taxonomy.py` |
| **H** | **Reliability** | | |
| H1 | pass^1 | **IMPLEMENTED** | `metrics/pass_k.py` |
| H2 | pass^k | **IMPLEMENTED** | combinatorial estimator |
| H3 | Scenario-level uncertainty | **IMPLEMENTED** | bootstrap CIs |
| **I** | **Efficiency** | | |
| I1 | Action count | **IMPLEMENTED** | trial logs |
| I2 | Unnecessary actions | **IMPLEMENTED** | taxonomy labels |
| I3 | Retrieve / verify counts | **IMPLEMENTED** | per-trial aggregates |
| I4 | Wall-clock / tokens | **PARTIAL** | optional metadata; not required for reproducibility |
| **J** | **Reproducibility** | | |
| J1 | Deterministic scenario builders | **IMPLEMENTED** | versioned `research/scripts/v1_final_*` |
| J2 | Oracle validators | **IMPLEMENTED** | `benchmark/challenges/oracle.py` |
| J3 | Shallow baselines | **IMPLEMENTED** | solvability A0–A3 |
| J4 | Leakage audits | **IMPLEMENTED** | RF / shallow classifiers |
| J5 | Frozen interfaces | **IMPLEMENTED** | I3 / I4 specs |
| J6 | Seed control | **IMPLEMENTED** | `utils/seed.py` |
| J7 | Resume-safe execution | **PARTIAL** | research runners; CLI `--resume` reserved |
| J8 | Machine-readable results | **IMPLEMENTED** | JSONL + manifests |
| J9 | CLI | **PARTIAL** | validate/run/report/audit/prepare/train/build |
| J10 | QUICKSTART | **IMPLEMENTED** | `QUICKSTART_CAPABILITY.md` |

---

## Construct validation gates (G0–G7)

| Gate | Requirement | Status |
|---|---|---|
| G0 | Schema validation | **PASS** (ML-1M, LastFM) |
| G1 | Oracle existence / infeasibility | **PASS** (triad + cells) |
| G2 | Full-information solver | **PASS** (A0) |
| G3 | Tool-mediated A2 solver | **PASS** |
| G4 | Shallow heuristic audit | **PASS** (NV21) |
| G5 | Leakage classifier | **PASS** (structural RF≤0.50) |
| G6 | Matched-pair invariants | **PASS** (NV21 matching) |
| G7 | No oracle leakage to LLM | **PASS** (I3/I4 specs) |

---

## Expansion priorities (five-domain program)

1. Gate 0 dataset cards + prepare for Goodreads → Amazon-books → Yelp-2018  
2. Train BPR + LightGCN per new domain  
3. Capability-cell construct gates (deterministic)  
4. LLM smoke → pilot per passing cell  
5. Utility-first reporting on all final tables  

---

## Non-goals

- LLM-as-judge primary scoring  
- Demographic fairness claims without dataset support  
- Feature-count competition with τ-Rec  
- Silent overwrite of frozen SASRec triad or v1 diversify 240  
