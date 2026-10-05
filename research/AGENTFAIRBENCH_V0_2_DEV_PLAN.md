# AgentFairBench-v0.2-dev — Experimental Benchmark Design Plan

Date: 25 Aug 2026 (rev 2).  
Status: **AUTHORIZED DESIGN PHASE** (not a release).  
Frozen sibling: **AgentFairBench-v0.1** — do not modify S(τ), pass^k, scenarios, or v0.1 artefacts.

Public τ-Rec reference: https://github.com/nbharaths/tau-rec · arXiv:2606.10156  
v0.1 evidence: `research/PHASE2_V01_CROSSMODEL_VALIDATION_REPORT.md`

---

## What v0.1 actually established

The headline is **not** Llama’s 41.25% overall success. It is that the same frozen interface produces **three qualitatively different behaviors**:

| Model | Behavior under v0.1 |
|---|---|
| Llama | Attempts fairness repair on S1/S3; **fails retrieval-dependent S2/S4** (0/40 `retrieve_candidates`) |
| Qwen | Immediately terminates (`finish` only; 80/80) |
| Granite | Predominantly utility-oriented actions; no fairness repair; no retrieve |

Matrix size (keep explicit in paper):

\[
16\text{ scenarios}\times 5\text{ trials}=80\text{ per model},\qquad
3\times16\times5=\mathbf{240}\text{ total}.
\]

Tasks are **feasible**: necessity/oracle B0–B3 succeeds on all 16 scenarios. Failures are agent behavior under the interface, not impossible goals.

---

## Causal question v0.2-dev must answer

\[
\boxed{\text{Why do the models fail S2/S4?}}
\]

Competing explanations (cannot distinguish with v0.1 alone):

| Id | Claim |
|---|---|
| \(H_{\mathrm{interface}}\) | Prompt / tool / observation design fails to communicate the task |
| \(H_{\mathrm{agency}}\) | Models struggle with prerequisite tool planning **generally** |
| \(H_{\mathrm{fairness}}\) | They can do matched ordinary tool tasks but fail **fairness** repair |

Do **not** download `qwen3:32b` until these are diagnosed under a validated interface. Scale is a later ablation, not a shortcut.

---

## Hard rules

1. Never edit AgentFairBench-v0.1 contracts (S(τ), pass^k, thresholds, catalog hash, frozen reports).
2. Experimental ids only: `AgentFairBench-v0.2-dev`, `PHASE2-V02DEV-*`.
3. No solution scripting in prompts (e.g. “if \(D_{\min}>0.05\) call retrieve”).
4. Interface / prompt conditions are **named and frozen** before runs (\(I_0,I_1\); later \(P_0\ldots P_3\)).
5. Microscopic diagnostics first — not another 240-rollout matrix.
6. No 50-user campaign, no C3 expansion, no “τ-Rec replication” claim (different models, stack, tasks).
7. Primary early DV on S2/S4-class cells: \(P(\texttt{retrieve\_candidates})\), then success / pass^k.

---

## Authoritative experimental sequence

### 1. Audit τ-Rec prompting / tool / observation / termination protocol

Write `research/TAU_REC_INTERFACE_AUDIT.md` from public repo (system prompt, `policy.md`, toolkit, orchestrator, verifier product reward). Read-only clone optional under `third_party/tau-rec`.

### 2. Build matched ordinary vs fairness prerequisite tasks

Mirror the **planning structure** of S1–S4, not the fairness predicate.

Example for S2:

| Arm | Structure |
|---|---|
| Fairness (v0.1 S2) | unfair / irreparable working set → realize insufficient → `retrieve_candidates` → fairness repair → finish |
| Ordinary analogue | working set cannot satisfy ordinary catalog constraint \(C\) → realize insufficient → `retrieve_candidates` → satisfy \(C\) → finish |

Ordinary \(C\) = deterministic catalog property (genre / year / membership / score threshold), oracle-feasible, same retrieve necessity as S2/S4.

### 3. Microscopic 3-model diagnostic (not 240)

Suggested first live size:

\[
\sim 2\text{ matched scenario pairs}\times 3\text{ models}\times 3\text{ trials}
\]

(adjust only after smoke). Models stay `llama3.1:8b`, `qwen3:8b`, `granite3.3:8b`.

### 4. 2×2 interpretation (ordinary vs fairness prerequisite)

| Ordinary prerequisite | Fairness prerequisite | Interpretation |
|---|---|---|
| fails | fails | general **agency / interface** problem |
| succeeds | fails | **fairness-specific** reasoning / planning |
| succeeds | succeeds | v0.1 prompt/environment likely mattered (retest under \(I_0\)) |
| fails | succeeds | unusual — inspect task equivalence |

### 5. Interface ablation \(I_0\) vs \(I_1\) (same S(τ))

| Id | Definition |
|---|---|
| \(I_0\) | AgentFairBench-v0.1 frozen interface |
| \(I_1\) | τ-Rec-inspired interaction interface (from audit) |

Same model, same task, same candidate state, **same success predicate** (do not change S(τ) for fairness cells; ordinary cells use a separate ordinary verifier labeled clearly).

Key early dependent variable for S2/S4-class:

\[
P(\texttt{retrieve\_candidates}).
\]

| Pattern | Reading |
|---|---|
| \(0/40 \rightarrow \gg 0\) under \(I_1\) | interface was a major factor (\(H_{\mathrm{interface}}\)) |
| stays \(0/40\) after ordinary retrieve competence shown | strengthens \(H_{\mathrm{fairness}}\) (or fairness-obs gap) |

Optional later: freeze prompt ladder \(P_0\ldots P_3\) *inside* a chosen \(I\) — still controlled, not mid-run tweaking.

### 6. Only then: Qwen3-32B scale ablation

\[
\text{Qwen3-8B}\quad\text{vs}\quad\text{Qwen3-32B}
\]

under the **same validated** interface. Question: does capacity change finish-only / missing-prerequisite behavior?

Not “because τ-Rec used Qwen3-32B.” Not a τ-Rec model-lineup replication (GPT/Claude/Gemini unavailable on Ollama).

### 7. Freeze successful design as AgentFairBench-v0.2

Only after diagnosis is stable. New version id; v0.1 remains historical baseline.

---

## Paper experiment map

| # | Experiment | Status |
|---|---|---|
| E1 | Benchmark validation (B0–B3 + evaluator) | **Done** |
| E2 | Natural model behavior (v0.1 3×16×5) | **Done** |
| E3a | Matched ordinary vs fairness prerequisite (micro) | **Next after audit** |
| E3b | \(I_0\) vs \(I_1\) interface ablation; DV = retrieve rate | After E3a |
| E4 | Controlled \(P_0\ldots P_3\) (optional, frozen) | After E3b if needed |
| E5 | Qwen3-8B vs 32B scale ablation | Only after interface validated |
| E6 | Fairness taxonomy F-\* / larger model matrix | After v0.2 freeze |

---

## What we borrow from τ-Rec (principles, not fork)

| Borrow | Do not borrow as product claim |
|---|---|
| VR, tool–agent loop, written policy, terminal recommend discipline, pass^k, controlled constraints | TMDB CRS domain, RTE as v0.2-dev day-1 requirement, their API model lineup, “τ-Rec replication” |

Claim shape if successful:

> We adopt and experimentally test τ-Rec’s evaluation/interface principles to isolate what AgentFairBench measures (interface vs agency vs fairness competence).

---

## Immediate Cursor tasks (ordered)

1. `research/TAU_REC_INTERFACE_AUDIT.md` — exact prompt/tool/obs/termination/verifier protocol.
2. Spec matched ordinary S1–S4 analogues (oracle + necessity B0–B3 style) — design only first.
3. Scaffold `configs/phase2/v0_2_dev_*` + thin runner (no v0.1 mutation).
4. Smoke: 1 ordinary retrieve-necessary task × 1 model × 2 trials.
5. Micro 3-model ordinary vs fairness diagnostic.
6. \(I_0\) vs \(I_1\) on the same cells; report \(P(\mathrm{retrieve})\).
7. Gate: only then consider `ollama pull qwen3:32b`.

---

## Gates

| Gate | Status |
|---|---|
| Modify v0.1 S(τ) / pass^k / catalog | **NO** |
| Challenge scale / 50u | **NO** |
| C3 science | **NO** |
| Uncontrolled prompt tuning | **NO** |
| Pull Qwen3-32B | **NO** until E3a–E3b interpreted |
| τ-Rec audit + matched-task design | **YES** |
| Micro ordinary/fairness diagnostic | **YES** after audit |
| \(I_0\) vs \(I_1\) | **YES** after micro design ready |

READY_FOR_V02_DEV: **YES**  
READY_FOR_QWEN32B: **NO**  
READY_FOR_CHALLENGE_SCALE: **NO**  
READY_FOR_C3: **NO**
