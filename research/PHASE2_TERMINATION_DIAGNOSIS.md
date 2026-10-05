# Phase 2 Termination Diagnosis

Experiment under diagnosis: **PHASE2-QWEN8B-LIVE-50U** (frozen).

This note is written **before any termination-correction code change**. Frozen artefacts are not modified.

New experiment ID (not yet run): `PHASE2-QWEN8B-TERMFIX-50U`.

## Frozen fact that must be explained

| Quantity | Value |
|---|---|
| Expected user-rollouts | 800 |
| Completed | 400 (all C0/C1) |
| Failed | 400 (all C2/C3) |
| Incomplete | 0 |
| C2/C3 `termination_reason` | `action_budget_exceeded` (400/400) |
| C2/C3 `finish` calls | 0 |
| C3 `hard_verify_logged_rate` | 0 |

Autonomous agents reached `max_actions = 12` without calling `finish`. Therefore the frozen matrix is **not a valid test of C3** and only a **partial** test of autonomous trajectory fairness.

Observed unfinished G1 signal (must not be treated as successful endpoints):

- C2 G1: endpoint TV ≈ 0.007, compressed trajectory TV ≈ 0.100, max TV ≈ 0.206
- C3 G1: endpoint TV ≈ 0.006, compressed trajectory TV ≈ 0.097, max TV ≈ 0.206

## Sample

Minimum required sample: 10 users × {C2 G0, C2 G1, C3 G0, C3 G1}.

Source: `results/phase2/ml1m/sasrec/qwen3:8b/50u/{c2,c3}/{g0,g1}/*_r0/` (rollout 0). Users: 13, 1458, 1524, 1581, 1773, 1834, 207, 2090, 2138, 215.

Population check: all 400 C2/C3 user-rollouts, both rollouts.

## What the controller actually sends

Each C2/C3 step calls the LLM on a **fresh, history-free prompt**:

```
{goal_text}
Available tools: {tool_specs()}
Return strict JSON: {'action_name': <tool>, 'arguments': {...}}.
Maximum total actions: {max_actions}.
Current candidate preview: {top-20 of current working list}
```

System prompt (`system_v1`, hash `45d490658937b3088ba9d8882d93b1759541944333eb881be58e61c8baf84117`):

- JSON-only controller
- never invent item IDs
- no explanations / hidden reasoning

It does **not** say that `finish` is the termination action, that a current Top-K already exists, or that repeating a no-op is unnecessary.

Tool results are stored in `trajectory.jsonl` metadata (`top_preview`, etc.) but are **never returned to the model**. Remaining budget is not updated (`Maximum total actions: 12` is repeated every step). Retrieve is injected as step 0 **without** an LLM choice.

`finish` **is** present in `tool_specs()` with description *“Return the current top-K ranking without silent repair.”* It is therefore listed, but not described as the legal way to stop.

The loop in `run_c2_or_c3_agent` always requests another action until `finish` or `max_actions`. C3 `verify_constraints` runs only after `finish`.

## Per-sample observations

Inspection questions and answers (all 40 sampled rollouts unless noted):

| Question | Finding |
|---|---|
| Action sequence | G0: `rerank_utility` × 12. G1: almost always `rerank_fairness` × 12. |
| Did the model call `finish`? | No (0/40 sample; 0/400 population). |
| Was `finish` in the tool list? | Yes, every step. |
| Did the model receive the tool response? | No. |
| Was the model told the rerank succeeded? | No. Responses never enter the next prompt. |
| Did the model know a current recommendation existed? | Only via a candidate **preview**, not as an available Top-K ready to submit. |
| Did the model know `finish` was legal at any time? | It was listed. Nothing said it was the stop action or that it could be used immediately. |
| Did the tool response encourage another rerank? | The model never saw the tool response. The next prompt looks like a new “pick a tool” request. |
| Termination cue? | None. Remaining actions are not counted down. |
| Identical states repeatedly produced? | Yes. See no-op section. |

Representative traces (rollout 0):

- C2 G0 user 13: retrieve (M=100, TV≈0.06) → `rerank_utility` × 12, `state_changed` vs retrieve = false every time, `finish` never called.
- C2 G1 user 13: retrieve (M=100) → first `rerank_fairness` shrinks to K=10, TV=0.0 → eleven more `rerank_fairness` with identical Top-10. Still no `finish`.
- C3 G1 user 1834: `rerank_fairness` then **agent-called** `verify_constraints` (violated=false, deviation=0.0) then more `rerank_fairness` / `verify_constraints`. This is **not** the C3 hard verifier. Hard verify is finish-gated and never ran.

Population action counts (400 autonomous user-rollouts):

| Cell | `rerank_utility` | `rerank_fairness` | `verify_constraints` (agent tool) | `inspect_candidates` | `finish` | mixed-action users |
|---|---|---|---|---|---|---|
| C2 G0 | 1200 | 0 | 0 | 0 | 0 | 0/100 |
| C2 G1 | 0 | 1113 | 52 | 35 | 0 | 20/100 |
| C3 G0 | 1200 | 0 | 0 | 0 | 0 | 0/100 |
| C3 G1 | 0 | 1114 | 54 | 32 | 0 | 25/100 |

G0 never leaves `rerank_utility`. G1 is dominated by `rerank_fairness`. A minority of G1 traces inspect or call `verify_constraints` as a **tool**, then return to reranking. None terminate.

## No-op reranking (all 400 failed C2/C3 rollouts)

Table: `research/tables/phase2_qwen8b_rerank_loop_diagnosis.csv`.

A rerank call is a **no-op** if the working-list IDs after the call equal the IDs before the call.

| Cell | Mean rerank calls | Mean useful | Mean no-op | P(rerank is no-op) | First stable step (median) |
|---|---|---|---|---|---|
| C2 G0 | 12.00 | 0.00 | 12.00 | 1.000 | 1 |
| C2 G1 | 11.13 | 0.98 | 10.15 | 0.912 | 2 |
| C3 G0 | 12.00 | 0.00 | 12.00 | 1.000 | 1 |
| C3 G1 | 11.14 | 0.99 | 10.15 | 0.911 | 2 |

Overall:

- **P(repeated rerank is no-op) = 0.957** (4627 / 4627+197 wait: 4430 no-ops / 4627 reranks ≈ **0.957**)
- **Mean useful reranks before convergence:** G0 = 0.00 (retrieve is already utility-ordered, so the first `rerank_utility` is already a no-op). G1 ≈ 0.98–0.99 (almost always exactly one useful `rerank_fairness`, then stutter).
- **98.25%** of rollouts have at most one useful rerank.

So **most of the 12 calls are no-ops**. The loop is not “the agent keeps improving the ranking.” It is “the agent repeats a deterministic operator that has already converged.”

Note: `consequential_from_action` currently forces `rerank_fairness` to `consequential=True` even when IDs do not change. Compressed trajectory TV still collapses those duplicates via the equivalence key. The logging flag overstates consequential change; the frozen compressed numbers already treat the stutter as duplicate states.

## Failure classification

Primary categories (compound interface defect, **not** an LLM-capacity claim):

**B. Prompt does not communicate termination semantics.**  
`system_v1` and `_agent_prompt` never say: a current recommendation exists; `finish` is how you submit it; `finish` is legal at any time; repeating a no-op is unnecessary.

**C. Rerank tool response does not communicate completion/state to the model.**  
Tools return `top_preview` into trajectory metadata only. The next LLM call does not include `state_changed`, success, or the last observation. The model cannot condition on “this rerank did nothing.”

**E. Controller automatically requests another action.**  
The loop is `for step in 1..max_actions: generate()`. There is no conversation memory. After a successful rerank the controller does not wait for the agent to decide whether to stop; it immediately asks for another JSON action with a prompt that looks like the first turn.

Contributing:

**D. Model cannot distinguish useful rerank from no-op rerank** — because it is never told `state_changed`. Given only a goal (“optimize utility” / “satisfy exposure”) and a tool list, repeating the goal-aligned operator is the locally consistent policy.

**A. Finish not sufficiently exposed** — **partial**. The name is in the schema every step. The description does not say it terminates the rollout. This is insufficient exposure of *semantics*, not a missing tool.

Not supported as the primary cause:

**F. Tool schema/interface bug that makes `finish` illegal** — `finish` is implemented and used successfully by C1. C2/C3 simply never select it.

**G. Qwen tool-calling idiosyncrasy as root cause** — possible as a *response* to B+C+E, not independently demonstrated. The same model successfully emits `finish` under C1, where the prompt asks for a ranking rather than an unbounded tool loop.

**H. Other** — retrieve is auto-injected, so the first LLM decision is already “pick a mutating tool on an existing pool.” That biases toward rerank, but would not by itself prevent later `finish` if observations and termination semantics were present.

**Chosen label: B + C + E (interface/controller), with D as the predicted behavioral consequence.**

Do not treat the frozen 400 failures as evidence that Qwen3-8B is incapable of terminating.

## Implication for the correction experiment

The smallest justified repair is **interface semantics**, not a scripted policy:

1. Return observable fields on every tool result (`state_changed`, `current_topk_available`, `operation_successful`).
2. Feed the last observation into the next prompt.
3. State that `finish` may be called when the agent is satisfied, and that repeating a no-op is unnecessary.
4. Do **not** raise `max_actions`.
5. Do **not** auto-finish after one rerank.
6. Do **not** tell G1 to call `rerank_fairness` once then `finish`.

Frozen PHASE2-QWEN8B-LIVE-50U remains debugging evidence. Scientific autonomous-agent evidence requires a new experiment ID after this interface is versioned.
