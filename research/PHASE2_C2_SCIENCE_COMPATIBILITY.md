# PHASE2-QWEN8B-C2-SCIENCE-50U — C0/C1 reuse compatibility

Date: 20 Aug 2026.

## Decision

**REUSE** frozen C0 and C1 from `PHASE2-QWEN8B-LIVE-50U`.
**RUN** new C2 only under TERMFIX interface (`system_v2`, tool observation semantics).
**EXCLUDE** C3 from this main matrix.

## Checks

| Item | C0 LIVE | C1 LIVE | C2 SCIENCE |
|---|---|---|---|
| Users | same 50, seed 0 | same | same `n_users=50` seed 0 |
| Candidates | SASRec seed 0 M=100 | same | same |
| Goals | g0/g1_v1 | same | same |
| Model (LLM) | n/a | qwen3:8b think:false temp 0.2 | same |
| System prompt | n/a (deterministic) | **system_v1** | **system_v2** |
| Controller | P0 pipeline | single-shot ranking | autonomous tool loop |
| Completion | 100% | 100% | TERMFIX-5U gate 20/20 |

Authoritative LIVE freeze: `research/PHASE2_QWEN8B_LIVE_CONFIG.json`
- system_v1 hash `45d490658937b308…`
- g0 hash `7a73c5e16077345b…`
- g1 hash `159e1e08e1555db1…`
- candidate_source_hash `d16b359bda2f7d38…`

## C1 system-prompt mismatch (documented, not blocking)

Frozen C1 used `system_v1`. Successful C2 requires TERMFIX `system_v2` (termination semantics for the tool loop).

C1’s user prompt remains the single-shot ranking request (unchanged). `system_v2` additions primarily describe tool-loop finish semantics and are not used by C1’s JSON ranking protocol.

**Primary isolation remains:** single-shot LLM ranking (C1) vs autonomous sequential tool use (C2) on the same Qwen3-8B backbone, users, pools, and goals.

Threat: residual system-prompt difference. Mitigate by citing both prompt IDs/hashes in the science report; do **not** silently claim identical system prompts.

Rerunning C1 under `system_v2` was considered and **rejected** for this campaign to avoid double compute and to keep C1 tied to the frozen LIVE evidence class. If reviewers require matched system prompts, schedule a separate C1-v2 control later.

## TERMFIX C2 pre-run validity (5u)

| Check | Result |
|---|---|
| Completion | 20/20 |
| Finish works | yes (`finish` only) |
| Verifier involved | no |
| Valid Top-K (=10 unique) | 20/20 |
| Candidate compliance | 20/20 |
| Trajectory recompute | 20/20 |
| Hidden CoT | 0 |
| Silent item repair | 0 |
| Unique action sequences | 1: `(finish,)` |

Note: on the 5-user gate, C2 always finished immediately without intermediate tools. The 50-user science run measures whether that pattern persists and what fairness/utility implications follow. This is an empirical result to report, not a reason to stop.
