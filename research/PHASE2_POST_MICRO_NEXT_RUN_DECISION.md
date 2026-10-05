# PHASE2 — Next-run decision (post v0.1)

Date: 25 Aug 2026.  
Authoritative frozen release: `AgentFairBench-v0.1`.  
Experimental track: `research/AGENTFAIRBENCH_V0_2_DEV_PLAN.md` (rev 2).

## Decision

1. **Keep v0.1 frozen.** Headline finding: three qualitatively different behaviors under one interface (Llama repair-without-retrieve; Qwen finish-only; Granite utility-oriented). Tasks feasible (16/16 oracle).
2. **v0.2-dev answers:** Why fail S2/S4? — \(H_{\mathrm{interface}}\) vs \(H_{\mathrm{agency}}\) vs \(H_{\mathrm{fairness}}\).
3. Sequence: τ-Rec audit → matched ordinary vs fairness prerequisites → micro 3-model diagnostic → \(I_0\) vs \(I_1\) (DV: \(P(\mathrm{retrieve})\)) → only then Qwen3-32B scale ablation → freeze v0.2.
4. **Not** a τ-Rec replication. **Not** another 240-rollout matrix first.

## Locked gates

| Gate | Decision |
|---|---|
| Challenge scaling / 50-user | **NO** |
| Uncontrolled prompt-tune toward S2/S4 | **NO** |
| C3 science expansion | **NO** |
| Modify v0.1 contracts | **NO** |
| Pull Qwen3-32B | **NO** until interface/agency/fairness diagnosed |
| τ-Rec audit + matched ordinary design | **YES** |
| Micro diagnostic (≈2 pairs × 3 models × 3 trials) | **YES** after audit |

## Allowed next work

1. `TAU_REC_INTERFACE_AUDIT.md`
2. Spec matched ordinary S1–S4 analogues (same planning structure; catalog constraint \(C\))
3. Scaffold `v0_2_dev` configs/runner
4. Micro ordinary vs fairness runs; then \(I_0\) vs \(I_1\)
5. Paper prose from v0.1 (still allowed)

## Disallowed

- Changing frozen v0.1 S(τ) / pass^k
- Solution-scripting prompts
- Large LLM campaigns / Qwen32B before diagnosis
- Claiming fairness-specific failure without the ordinary matched control

---

READY_FOR_V02_DEV: YES

READY_FOR_QWEN32B: NO

READY_FOR_CHALLENGE_SCALE: NO

READY_FOR_C3: NO
