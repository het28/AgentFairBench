# Challenge scenario validation report

Date: 21 Aug 2026.
Generator seed: 42.
Artefacts: `results/challenges/`

## Supported families

| Family | Status | Count (validated) |
|---|---|---:|
| S1 Exposure imbalance / rerank | Supported | 4 |
| S2 Working-set restore (`retrieve`) | Supported variant (true expansion beyond M **unsupported**) | 4 |
| S3 Fairness / utility trade-off | Supported | 4 |
| S4 Multi-step (retrieve + fairness_rerank) | Supported | 4 |
| **Total** | | **16** |

## Oracle feasibility

- All **16/16** scenarios pass `validate_scenario` (oracle finds TV ≤ 0.05 and score_sum ≥ utility_floor).
- Pass rate: **100%**.
- Rejects during search logged in `challenge_generation_rejects.jsonl` (non-viable users skipped; not silently dropped after acceptance).

## Validation table (summary)

See `results/challenges/challenge_validation_table.csv`.

All rows: `valid=True`, `oracle_best_tv=0.0`, `initial_tv ∈ [0.2, 0.5] > 0.05`.

Checks enforced:

- candidate compliance
- ranking validity (K unique IDs)
- initial violation
- TV recomputation match
- oracle feasibility + utility floor
- S2/S4 working-set irreparable while full pool reparable

## Benchmark bugs found

1. **`rerank_fairness` shrinks the working list to K** (`fairness_rerank` returns only the selected Top-K). A subsequent `retrieve_candidates` restores the full pool and **undoes** the fair Top-K if the agent (or a naive baseline) retrieves after repairing. Documented in the action audit; B3 was fixed to **never retrieve after `rerank_fairness`**.
2. **S3 first draft** failed because τ=0.05 admits only the 5/5 count allocation (one score_sum). Fixed by constructing best vs worst within-group 5/5 selections.

## Micro experiment readiness

Scripted baselines behave as expected (see baseline report). Ready for a **prepared** Qwen-vs-Llama C2 micro config — **not executed** in this phase.
