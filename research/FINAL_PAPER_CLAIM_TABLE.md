# Final paper claim table

**Date:** 2026-08-28

| claim_id | candidate_claim | RQ | required_evidence | current_evidence | datasets | rankers | agents | status | threats | artifact_sources |
|---|---|---|---|---|---|---|---|---|---|---|
| C1 | Verifiable agentic RecSys benchmark protocol | RQ1 | MATCHED_SUCCESS + oracle | 1200 v1 rollouts | ML-1M, LastFM | 3+2 | qwen32, gemma27 | **SUPPORTED_WITH_SCOPE** | v1 observability caveat | `FINAL_1200_ROLLOUT_CONSOLIDATION.md` |
| C2 | Oracle-validated necessity scenarios | RQ2 | Deterministic gates | v1 N1/N2 + v2 F1-F6 oracle PASS | ML-1M | SASRec+ | — | **SUPPORTED** | v1 shortcut; v2 early | `necessity_v2/scenarios.jsonl` |
| C3 | Process-level evaluation beyond endpoint | RQ1 | Endpoint/process mismatch | 84 FEP cases; 0 unfair-success | ML-1M, LastFM | all | qwen32, gemma27 | **SUPPORTED** | — | `final_consolidation/` |
| C4 | Retrieval necessity operationalizable | RQ2 | ND_retrieve | v1 ND=1.0; v2 leakage PASS | ML-1M | SASRec | — | **SUPPORTED_WITH_SCOPE** | v1 ≠ deep reasoning | `FINAL_NECESSITY_V2_LEAKAGE_AUDIT.md` |
| C5 | Cross-ranker generalization | RQ3 | 3 paradigms | 720 ML-1M rollouts | ML-1M | 3 | qwen32, gemma27 | **SUPPORTED** | SASRec different split | `CROSS_RANKER_RESULTS_REPORT.md` |
| C6 | Cross-dataset generalization | RQ3 | ≥2 domains | 480 LastFM rollouts | LastFM | 2 | qwen32, gemma27 | **PRELIMINARY** | 2/5 domains only | `LASTFM_RESULTS_REPORT.md` |
| C7 | Agents distinguish F1 vs F2 when metadata matched | RQ2 | v2.1 micro | F2 MS=100%; F1 retrieve=0% (utility-blind) | ML-1M | SASRec | qwen32, gemma27 | **PRELIMINARY** | agents fail F1 prerequisite | `NV2_V21_MICRO_RESULTS.md` |
| C-INF | Infeasibility recognition via I4 | RQ2 | N4 micro | Gemma 100% report; Qwen 12.5% | ML-1M | SASRec | qwen32, gemma27 | **PRELIMINARY** | model-dependent | `N4_I4_MICRO_RESULTS.md` |
| C8 | Fairness framing ≠ harder | RQ1 | Matched I3 arms | Not supported v1 | ML-1M | SASRec | qwen32, gemma27 | **REJECTED** | — | `ordinary_vs_fairness.csv` |
| C9 | AFD novel metric | — | — | r≈1 with compressed TV | — | — | — | **REJECTED** | — | negative evidence preserved |
