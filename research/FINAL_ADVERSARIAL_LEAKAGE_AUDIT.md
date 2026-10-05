# Final adversarial leakage audit

**Gate:** `CONSTRUCT_ENTAILED_OBSERVABILITY`  

## Verdict

**Critical finding (must be disclosed):** `working_equals_pool` alone predicts retrieve necessity with ~100% accuracy across all audited corpora. This is **structurally entailed** by the N1/N2 construct: N1 loads the full M=100 pool into the working set; N2 truncates the working set while keeping the full pool reachable. The field is agent-visible in I3 initial observations. Therefore perfect retrieval discrimination does **not** prove deep feasibility reasoning — a one-step policy `if not working_equals_pool: retrieve` would match current results. **This is not hidden-label leakage**, but it **is** a construct-validity limitation that must be addressed in the paper (e.g., N3/N4 tasks, ablations removing pool-equality signal).

## Method

- Label: `retrieve_required` (oracle; not shown to agents)
- Features: agent-visible I3 structural facts vs hidden metadata vs scenario-id tokens
- Classifiers: majority baseline, logistic regression, shallow decision tree (5-fold CV)
- Corpora: ML-1M (SASRec, BPR, LightGCN) + LastFM (BPR, LightGCN); fairness-arm scenarios only
- Scenarios audited: **120**

## Key findings

| Test | Max CV accuracy | Interpretation |
|---|---:|---|
| Scenario ID token (S2) — **not agent-visible** | 1.000 | Offline naming only |
| Hidden metadata only — **not agent-visible** | 1.000 | Should not reach agents |
| **`working_equals_pool` only (agent-visible)** | **1.000** | **Construct-entailed signal** |
| Pool/working sizes only (agent-visible) | 1.000 | Size shortcut risk |
| Feasibility facts only (agent-visible) | 1.000 | Intended structural signal |
| All agent-visible facts | 1.000 | Full observability |
| Counterfactual pair validity (A/B matched) | nan | Construct integrity |

## Implications for paper

1. **Perfect P(retrieve|B)=1 is not caused by scenario-ID leakage to agents** — IDs are internal.
2. **Agents receive explicit feasibility observability** via I3 neutral facts; discrimination
   measures whether models *use* this information correctly, not whether they infer hidden labels.
3. Reviewers should distinguish **oracle necessity** (evaluation) from **agent observability** (interface).
4. If `B_sizes_only` were near-perfect, we would flag a construct flaw; current evidence must be checked per corpus.

## STOP criteria

- Current gate: **CONSTRUCT_ENTAILED_OBSERVABILITY**
- A STOP condition applies only if agent-visible *non-feasibility* features trivially encode necessity.

Tables: `research/tables/leakage_audit/`
