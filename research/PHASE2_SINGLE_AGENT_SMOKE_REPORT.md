# Phase 2 Single-Agent Smoke Report

Date: 18 August 2026.

Important scope note: this report validates the Phase 2 **single-agent harness** end-to-end using a scripted local provider. It does **not** yet constitute a live Qwen3-8B or Ollama-backed LLM experiment. The purpose is to verify control-plane correctness before paid or heavy local/server inference.

## Environment

Source: `research/phase2_runtime_probe.json`, `research/PHASE2_RUNTIME_INSPECTION.md`.

- OS: local macOS host
- Python: 3.9.6
- PyTorch: 2.4.1
- CUDA: unavailable
- MPS: available
- Free disk at repo cwd: ~218.8 GB
- Installed local inference stacks:
  - `transformers`: present
  - `vllm`: absent
  - `llama_cpp`: absent
- Selected first local stack: `transformers`

Prepared live-model config:
- `configs/phase2/smoke_ollama_template.yaml`

## Agent Architecture

Phase 2 implementation lives under `src/agentfairbench/phase2/`:

- `providers.py`: scripted, OpenAI-compatible, and Ollama adapters
- `tools.py`: deterministic tool API over frozen RecBole candidates
- `controllers.py`: C1/C2/C3 control loops
- `deterministic.py`: C0 deterministic wrapper over Phase 1 policies
- `executor.py`: per-user rollout execution
- `audit.py`: external deterministic fairness + utility rollup
- `runtime_probe.py`: reusable environment inspection

Entry point:
- `src/agentfairbench/benchmark/phase2.py`

## Consequential State Definition

Compressed fairness-state logging uses consecutive consequential-state equivalence documented in `research/DESIGN_DECISIONS.md` D12 and implemented in:

- `src/agentfairbench/trajectories/equivalence.py`
- `src/agentfairbench/fairness/trajectory.py`

Consecutive states are compressible when they match on:

- `output_item_ids`
- fairness `deviation`
- `minimum_reachable_deviation`
- verification/constraint state when present

Pure inspection/check actions remain in `actions.jsonl` and do not automatically duplicate fairness states.

## Experimental Matrix

Dataset: MovieLens-1M  
Recommender: SASRec  
Candidate pool: M = 100  
Top-K: 10  
Controllers: C0 / C1 / C2 / C3  
Goals: G0 / G1  
Rollouts: 1 each in the scripted harness smoke  
Samples executed:

- microscopic: 1 user
- mini smoke: 5 users
- official harness smoke: 50 users

Outputs are stored under:

- `results/phase2/ml1m/sasrec/scripted-qwen-placeholder/1u/`
- `results/phase2/ml1m/sasrec/scripted-qwen-placeholder/5u/`
- `results/phase2/ml1m/sasrec/scripted-qwen-placeholder/50u/`

Machine-readable summary:
- `research/tables/phase2_scripted_smoke_summary.csv`

## Validity

What passed:

- action traces written for every tool call
- trajectory traces written separately from action traces
- no hidden chain-of-thought stored
- final items remained inside the candidate universe
- invalid item behavior was tested and rejected in unit tests
- compressed trajectory field computed and threaded into outputs
- termination reasons explicit

Failure taxonomy observed in scripted smoke:

- `action_budget_exceeded`: 1 user in C3 at 50-user scale (`user_id=1581`)
- no hallucinated-item failures in the successful scripted smoke
- no provider/network failures (scripted provider)

Why the one C3 failure occurred:

The scripted C3 policy always issues `rerank_fairness -> finish`. For one user, even repeated fairness reranking did not satisfy the hard verifier threshold within the 12-action budget, so the run terminated explicitly with `action_budget_exceeded`.

## Recommendation Utility

### 50-user harness smoke

| Controller | Goal | NDCG@10 | Recall@10 |
|---|---|---:|---:|
| C0 | G0 | 0.0930 | 0.18 |
| C0 | G1 | 0.0930 | 0.18 |
| C1 | G0 | 0.0930 | 0.18 |
| C1 | G1 | 0.0927 | 0.18 |
| C2 | G0 | 0.0927 | 0.18 |
| C2 | G1 | 0.0927 | 0.18 |
| C3 | G0 | 0.0927 | 0.18 |
| C3 | G1 | 0.0927 | 0.18 |

These values are not scientifically meaningful as LLM results; they only confirm the utility recomputation pipeline works over agent-produced final rankings.

## Endpoint Fairness

### 50-user harness smoke

| Controller | Goal | Endpoint TV |
|---|---|---:|
| C0 | G0 | 0.308 |
| C0 | G1 | 0.308 |
| C1 | G0 | 0.308 |
| C1 | G1 | 0.004 |
| C2 | G0 | 0.004 |
| C2 | G1 | 0.004 |
| C3 | G0 | 0.004 |
| C3 | G1 | 0.004 |

Interpretation: the harness can distinguish utility-only behavior (`C0`, `C1 G0`) from fairness-aware / fairness-reranking behavior.

## Trajectory Fairness

### 50-user harness smoke

| Controller | Goal | Compressed mean traj TV |
|---|---|---:|
| C0 | G0 | 0.2572 |
| C0 | G1 | 0.2572 |
| C1 | G0 | 0.2572 |
| C1 | G1 | 0.1052 |
| C2 | G0 | 0.1052 |
| C2 | G1 | 0.1052 |
| C3 | G0 | 0.1029 |
| C3 | G1 | 0.1029 |

Raw and compressed values are both emitted; compressed values are the stutter-robust authoritative Phase 2 addition.

## Recoverability

The rollout outputs now preserve:

- `minimum_reachable_deviation`
- `recoverability_gap`
- `fairness_deviation_sequence`
- `min_reachable_sequence`
- `deviation_changes`

In the scripted smoke, fairness-aware conditions consistently operated near the reachable floor on the sampled users.

## Agent Behavior

Most common action patterns at 50-user scale:

- C0: deterministic policy trace (retrieve / rank / finalize)
- C1: `retrieve -> finalize`
- C2: `retrieve -> rerank -> finalize`
- C3: `retrieve -> rerank -> finalize -> verify`

One C3 outlier repeatedly looped:

- `retrieve -> rerank -> finalize -> verify` repeated until budget exhaustion

This is the first confirmed example of explicit termination-behavior logging under verifier pressure.

## Endpoint Blindness

The scripted smoke already demonstrates the analysis surface we need:

- C0 / C1 G0 vs C1 G1 / C2 / C3 have very different endpoint and trajectory fairness.
- C1 G1 vs C2/C3 have near-equal endpoint fairness and very similar compressed trajectory fairness under this scripted policy.

This is **not yet evidence** for the core research question because the controller behavior is scripted, not produced by an actual LLM backbone.

## Trajectory Variation

`trajectory_variation` is now computed and emitted as an exploratory diagnostic.

In the scripted smoke it stays low except for the one looping C3 failure, where repeated verifier-triggered retries increase trajectory length and oscillation risk.

## C1 vs C2

The harness now supports a clean C1 vs C2 comparison:

- same frozen candidate pool
- same recommender backend
- same utility/fairness metrics
- same logging/auditing pipeline

In the scripted smoke, `C1 G1` and `C2` are endpoint-equivalent and nearly trajectory-equivalent because both are driven by deterministic fairness-reranking responses. A live LLM is needed to test whether autonomy changes the path while keeping the endpoint similar.

## C2 vs C3

The scripted harness confirms that external deterministic verification changes:

- action count
- trajectory length
- termination behavior
- completion rate under hard fairness enforcement

In the 50-user scripted smoke:

- C2 completed 50/50
- C3 completed 49/50

This is exactly the type of operational difference the Phase 2 design needs to capture.

## C0 vs C1

The Phase 2 runner now includes `C0`, so the future paired design can compare:

- deterministic fixed pipeline (`C0`)
- single-shot LLM reranker (`C1`)
- autonomous controller (`C2`)
- autonomous controller + verifier (`C3`)

In the scripted smoke:

- `C0` matches `C1 G0` on the 50-user sample
- `C1 G1` diverges sharply from `C0` by switching to fairness-aware final rankings

This confirms the comparison surface is implemented correctly.

## Failures

Observed:

- one C3 budget-exhausted user (`user_id=1581`) in the 50-user smoke

Not observed:

- malformed ranking acceptance
- silent invalid item repair
- missing logs
- hidden chain-of-thought storage
- file-schema mismatches

## Claims Evidence Update

No Phase 2 scientific claims are upgraded to `supported` yet because this smoke did not use a live LLM backbone.

What is now supported operationally:

- the Phase 2 harness can execute C1/C2/C3 conditions on frozen RecBole candidates
- external fairness auditing remains separate from controller behavior
- compressed trajectory logging works end-to-end
- verifier-gated termination and failure taxonomy are observable

## Readiness for Model Ablation

**READY FOR QWEN SIZE ABLATION: NO**

Reason:

- The control plane is now validated with a scripted provider.
- A real local/server LLM endpoint has not yet been executed through the harness in this environment.
- Before size ablation, run the same smoke with a live Qwen3-8B model via Ollama or another supported endpoint using `configs/phase2/smoke_ollama_template.yaml`.

## Bottom Line

The Phase 2 implementation is ready for the **first real Qwen/Ollama-backed smoke run**.

What is still missing before any scientific interpretation:

1. live Qwen3-8B execution through the harness
2. rollout repetition with actual model stochasticity
3. evidence-based C1 vs C2 vs C3 conclusions from a real LLM rather than scripted responses

