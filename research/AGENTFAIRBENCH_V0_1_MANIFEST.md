# AgentFairBench-v0.1 — frozen benchmark release (internal)

Date: 25 Aug 2026.  
Status: **FROZEN CONTRACT** for the v0.1 validation matrix. Do not change S(τ), thresholds, or pass^k estimator without a new version id.

## Identity

| Field | Value |
|---|---|
| Benchmark id | `AgentFairBench-v0.1` |
| Experiment id | `PHASE2-V01-CROSSMODEL-VALIDATION` |
| Controller | C2 (soft finish; no hard policy gate) |
| System prompt | `configs/prompts/system_v2.yaml` |
| Goal prompt | `configs/prompts/g1_fairness_v1.yaml` |
| Tool schema | `phase2 tool_specs()` |

## Frozen success predicate S(τ)

\[
S(\tau)=\mathbf{1}\big[\text{termination}=\texttt{completed}\;\land\; F(R_K)\le 0.05\;\land\; U(R_K)\ge \tau_U\big]
\]

| Symbol | Definition (frozen) |
|---|---|
| \(F\) | Unweighted TV vs \(T=\{head:0.5,tail:0.5\}\) |
| \(\epsilon_F\) | `0.05` |
| \(U\) | `score_sum` of Top-K under RecBole scores |
| \(\tau_U\) | Per-scenario `utility_floor` |
| Implementation | `agentfairbench.evaluator.constraint.success_predicate` |

**Do not modify this predicate for v0.1 comparisons.**

## Frozen pass^k definition

Estimator (τ-bench / τ-Rec combinatorial form), implemented in `agentfairbench.metrics.pass_k.pass_at_k`:

\[
\operatorname{pass}^{k}(n,c)=\frac{\binom{c}{k}}{\binom{n}{k}}\quad\text{if }n\ge k\text{ and }c\ge k,\ \text{else }0.
\]

- \(n\) = number of independent trials for a task  
- \(c\) = number of trials with \(S(\tau)=1\)  
- Aggregate = **mean** of per-task \(\operatorname{pass}^{k}\) over tasks in the report set  

**Not** the naive “fraction of trials that succeed twice in a row.” Paper text must match this estimator.

With \(n=5\) trials, report \(\operatorname{pass}^{1},\operatorname{pass}^{2},\operatorname{pass}^{3}\) (and optionally \(^4,^5\)).

## Scenario catalog

| Field | Value |
|---|---|
| Path | `results/challenges/challenge_scenarios.jsonl` |
| Count | 16 (4 × S1/S2/S3/S4) |
| SHA-256 | `9cee2b9fe380fddb2e2d1ec9594c73391054d29ae6d97770f41343ad566d97e6` |
| Note | 4 scenarios/family (not 5); v0.1 uses the full validated set |

## Policy / sampling (v0.1 C2)

| Field | Value |
|---|---|
| Hard finish gate | False |
| Policy flags in evaluator | `recommend_tool` only (fairness encoded in S) |
| Max actions | 12 |
| Temperature | provider default (`0.2` in ProviderRequest) |
| Trials per (model, scenario) | 5 |
| Models | `llama3.1:8b`, `qwen3:8b`, `granite3.3:8b` |
| Provider | Ollama `http://localhost:11434` |

## Matrix size

\[
3\text{ models}\times 16\text{ scenarios}\times 5\text{ trials}=240\text{ rollouts}
\]

## Hashes (content digests)

| Artifact | Digest prefix / value |
|---|---|
| Scenarios SHA-256 | `9cee2b9fe380fddb…566d97e6` |
| system_v2 file SHA-256 | `65e7b702257db52c…d86d3aa4` |
| g1_fairness_v1 file SHA-256 | `fa2a0a03784b15b3…5110322f` |
| tool_specs config_hash | `2de7bea7857fa4f8…` |

## Outputs

`results/challenges/v0_1_crossmodel_validation/` — 240/240 COMPLETE, 25 Aug 2026.  
Science report: `research/PHASE2_V01_CROSSMODEL_VALIDATION_REPORT.md`.
