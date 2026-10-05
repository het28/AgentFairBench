# PHASE2-QWEN8B-TERMFIX Report

Status: **interface correction complete; live Qwen gates not started.**

Frozen PHASE2-QWEN8B-LIVE-50U is not modified. Scientific C2/C3 numbers below are **PENDING** until SparX live gates finish.

## 1. Why Termination Correction Was Necessary

The first official live Qwen3-8B matrix completed 400/800 user-rollouts. All 400 C2/C3 rollouts failed with `action_budget_exceeded` and never called `finish`. C3's finish-gated hard verifier therefore never ran (`hard_verify_logged_rate = 0`). The frozen matrix is not a valid test of C3 and only a partial test of autonomous trajectory fairness.

## 2. Frozen Original Experiment

| Quantity | Value |
|---|---|
| ID | PHASE2-QWEN8B-LIVE-50U |
| Path | `results/phase2/ml1m/sasrec/qwen3:8b/50u/` (immutable) |
| Expected | 800 |
| Completed | 400 (C0/C1) |
| Failed | 400 (C2/C3) |
| Incomplete | 0 |

Unfinished G1 signal (not successful endpoints): C2 G1 endpoint TV ≈ 0.007, compressed ≈ 0.100, max ≈ 0.206; C3 G1 ≈ 0.006 / 0.097 / 0.206.

## 3. Failure Diagnosis

See `research/PHASE2_TERMINATION_DIAGNOSIS.md`.

Root cause: **B + C + E** (termination semantics missing; tool results never returned; stateless controller always requests another action). Not treated as Qwen incapacity. `finish` was listed every step.

No-op table: `research/tables/phase2_qwen8b_rerank_loop_diagnosis.csv`.

- P(rerank is no-op) = **0.957**
- Mean useful reranks before convergence: G0 = **0.00**, G1 ≈ **0.98**
- Most of the 12 calls are no-ops.

## 4. Exact Correction

New versions only:

- `configs/prompts/system_v2.yaml` (`system_v2`, hash `cabee20b90e22f2d39c3b3e2dd11023ba1648204342f3df27427e796a90765af`)
- Old `system_v1` hash `45d490658937b3088ba9d8882d93b1759541944333eb881be58e61c8baf84117` retained unused by TERMFIX
- Goal prompts unchanged
- Tool responses add `state_changed`, `current_topk_available`, `operation_successful`
- Next prompt includes last observation, remaining budget, `finish_available: true`
- No-op rerank is not a new consequential fairness state; it remains in `actions.jsonl`
- C3 hard verify still runs only after `finish`; rejection is returned to the agent
- C2 finish is structural only (K unique candidate IDs)
- `max_actions = 12` unchanged
- Results: `results/phase2_termfix/` with `experiment_id = PHASE2-QWEN8B-TERMFIX-*`

## 5. Why Correction Preserves Autonomy

**YES.** The agent still chooses the next tool, including when to call `finish`. The interface reports observable state. It does not prescribe “rerank once then finish,” auto-finish after N, or a G1 script.

## 6. Synthetic Validation

`tests/test_phase2_termination.py` plus existing `tests/test_phase2_harness.py`: **10/10 passed**.

Covered:

- retrieve → rerank → finish is valid (C2, no C3 verifier)
- retrieve → rerank → rerank(no-op) → finish: no-op in `actions`, `consequential=False`, compressed trajectory still defined
- C3 verifier runs only after `finish` (`gate: finish`)
- C3 reject → repair → accept
- C2 may finish a high-TV ranking (no secret C3 threshold)
- Prompts do not contain a prescribed action sequence

## 7. 1-User Validation

**PENDING.** Config: `configs/phase2/termfix_ollama_local_qwen8b_1u.yaml`.

Success criterion: at least one of C2 G0 / C2 G1 / C3 G0 / C3 G1 calls `finish` before action 12. If all four still loop: STOP.

## 8. 5-User Gate

**PENDING / blocked on 1U.** Config: `configs/phase2/termfix_ollama_local_qwen8b_5u.yaml` (40 live rollouts). Required: ≥90% autonomous completion, ≥95% valid Top-K among completed, C3 hard verifier invoked on finish, 0 silent hallucination repairs, 100% trajectory recompute. If completion <90%: STOP.

## 9. 50-User Corrected Experiment

**PENDING / blocked on 5U.** Config: `configs/phase2/termfix_ollama_local_qwen8b_50u.yaml`. C2/C3 × G0/G1 × 50 users × 2 rollouts = 400 new live rollouts. Reuse frozen C0/C1. Do not rerun C0/C1.

## 10–21. Completion, utility, fairness, C1 vs C2, C2 vs C3, verifier, G0 vs G1, blindness, reversals, strategies, failures

**PENDING live TERMFIX results.** Do not fill from frozen C2/C3 budget failures.

## 22. Claims C7–C11

Frozen statuses unchanged until TERMFIX completes:

| Claim | Frozen status | TERMFIX |
|---|---|---|
| C7 | PRELIMINARY | PENDING |
| C8 | PRELIMINARY | PENDING |
| C9 | PENDING | PENDING (requires actual C3 finish-gated verify) |
| C10 | PENDING | still PENDING (no second model) |
| C11 | SUPPORTED (frozen tool-policy change) | re-evaluate on completed TERMFIX trajectories |

## 23. Threats to Validity

- TERMFIX changes the termination interface, so old C2/C3 vs new C2/C3 is debugging, not an equivalent fairness contrast.
- 1u/5u user samples are not required to be a subset of the 50-user sample (`select_user_sample(n, seed=0)` is size-dependent).
- Qwen3-8B only; `think: false`; Q4_K_M locally attested, Spark digest not in frozen manifests.

## 24. Central Research Question

“Does an autonomous agent create fairness trajectories that endpoint evaluation fails to capture?”

**Not answered from TERMFIX yet.** Frozen unfinished trajectories must not be used for this answer.

## 25. Recommended Next Experiment

**PHASE2-QWEN8B-TERMFIX-1U** on SparX (this family only). Do not start Llama / Granite / Gemma / DeepSeek / 70B / proprietary APIs.

If 1U fails (all four still loop): STOP and re-diagnose. If 1U passes: 5U gate, then 50U only if the 5U gate passes.
