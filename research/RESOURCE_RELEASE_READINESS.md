# Resource release readiness

**Date:** 2026-08-27

---

## Exists today

| Asset | Location | Paper-ready? |
|---|---|---|
| Scenario schema | `ChallengeScenario`, `BENCHMARK_SCENARIO_SPEC.md` | YES |
| I3 tool schema | `phase2/tools.py`, `I3_NEUTRAL_INTERFACE_SPEC.md` | YES (frozen) |
| Deterministic evaluator | `phase2/i3_neutral.py`, `evaluator/` | YES |
| Oracle validation | `ab_diversify.py`, diversify build scripts | YES |
| Trajectory logs | 240 `all_trials.json` + traces | YES |
| pass^k | `metrics/pass_k.py` | YES |
| Failure taxonomy | `capability_chain.py`, `FINAL_FAILURE_TAXONOMY.md` | YES |
| RecBole integration | `recbole/`, `configs/models/` | YES (ML-1M) |
| CLI | `agentfairbench.cli` validate/run/report | PARTIAL |
| Example agents | Ollama runners in `research/scripts/` | PARTIAL (not packaged) |
| Config manifests | freeze manifests, selection_manifest | YES |
| Tests | 153+ pytest | YES |

---

## Missing for strong release

| Gap | Priority |
|---|---|
| `benchmark_v1_final/` packaged namespace | CRITICAL |
| LastFM/DBbook adapters | CRITICAL for 3-dataset story |
| One-command reproduce 240 diversify | HIGH |
| Docker / environment pin (RecBole, Ollama) | HIGH |
| HuggingFace / Zenodo data card | MEDIUM |
| Precomputed candidate downloads | MEDIUM |
| Documentation site / quickstart video | LOW |

---

## Reproducibility checklist (240 diversify)

- [x] Frozen I3 hashes documented  
- [x] Scenario JSONL preserved  
- [x] all_trials.json + integrity audit  
- [x] Analysis scripts preserved  
- [ ] Single entry-point script in README  
- [ ] Pinned dependency versions file  

---

## Status

```
RECSYS_RESOURCE_STORY = WEAK → PROMISING after packaging + 2nd dataset
```
