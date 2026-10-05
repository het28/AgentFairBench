# AgentFairBench — Verifiable Fairness-Constrained Task Benchmark Spec

Date: 25 Aug 2026.  
Status: **FROZEN FOR DESIGN** (no new LLM matrix until this document is revised by explicit decision).  
Supersedes informal challenge framing for *future* work. Existing frozen micro / ablation / Phase 1–2 science artefacts remain valid evidence under prior specs; they are not overwritten.

---

## 0. One-sentence definition

**AgentFairBench** is a verifiable simulation benchmark for **fairness-constrained agentic recommendation**: it asks whether an autonomous recommender completed a recommendation task **fairly**, **reliably**, and through a **diagnosable process**, using deterministic rewards rather than LLM-as-judge evaluation.

Working title (updated):

> *Is the Recommendation Fair If the Process Wasn’t? Benchmarking Fairness-Constrained Task Execution in Agentic Recommender Systems*

---

## 1. Relationship to τ-Rec (philosophy, not clone)

### What τ-Rec establishes (borrow)

τ-Rec frames agentic conversational recommendation as constrained optimization over a tool–agent–user loop with:

- **Verifiable rewards (VR)** against typed catalog predicates (no LLM judge)
- **Multi-turn dialogue (MT)**
- **Tool use (TU)**
- **Policy checks (PC)**
- **Fresh catalog (FC)** (post-cutoff, refreshable)
- **pass^k reliability**
- **Hidden-intent / reveal-tagged elicitation (HI)**

Core τ-Rec question:

> Did the agent correctly complete the recommendation task?

### What AgentFairBench asks (complement)

> Did the agent complete the recommendation task **fairly**?  
> How did it reach that fair or unfair outcome?  
> Was a fair outcome still reachable after its actions?

We borrow the **evaluation philosophy** of τ-Rec (verifiable, tool-mediated, policy-aware, reliability-aware). We do **not** clone every τ-Rec feature for table parity.

### Positioning sentence (paper)

> τ-Rec advances agentic recommendation evaluation through verifiable task rewards, tool-mediated interaction, policy compliance, fresh-catalog evaluation, and repeated reliability assessment. Its task predicates, however, do not center on recommender-system fairness. AgentFairBench extends the verifiable-task paradigm to **fairness-constrained recommendation** and additionally audits how fairness **evolves** and becomes **recoverable or irrecoverable** during task execution.

---

## 2. Conceptual stack

```text
AgentFairBench =
  Verifiable fairness tasks   (Did it satisfy the task?)
+ Reliability (pass^k)        (Can it do so repeatedly?)
+ Trajectory audit            (How did fairness evolve?)
+ Recoverability              (Could it still repair?)
+ Failure attribution         (Why did it fail?)
```

Not:

```text
τ-Rec + one fairness column
```

---

## 3. Capability adoption map

| Capability | τ-Rec | AgentFairBench v1 (now) | AgentFairBench v1.x (near) | AgentFairBench v2 (later) | Rationale |
|---|---|---|---|---|---|
| **VR** Verifiable rewards | ✓ | **ADOPT** | — | — | Absolute. Deterministic \(F\le\epsilon\) ∧ \(U\ge\tau_U\) |
| **TU** Tool use | ✓ | **ADOPT** | — | — | Absolute. RecBole-backed tools |
| **PC** Policy checks | ✓ | **ADOPT** (fairness policy) | Harden C3 as PC | — | Absolute. Enforceable fairness policy |
| **pass^k** Reliability | ✓ | **ADOPT** (report on existing reps) | Standardize \(n\) trials | — | Absolute. Stochastic agents |
| **MT** Multi-turn dialogue | ✓ | **DEFER** | Light MT optional | Full user sim | Core fairness tasks do not require dialogue first |
| **FC** Fresh catalog | ✓ | **PARTIAL** (ID/tool-bound) | Opaque IDs + structured metadata | Refreshable catalog | Desirable; anti-memorization |
| **HI** Hidden / reveal intent | ✓ | **OMIT** | — | **ADOPT** as F-Reveal | Only if it strengthens fairness diagnosis |
| **FCstr** Fairness constraints | — | **OURS** | — | — | First-class task predicate |
| **TA** Trajectory audit | — | **OURS** | — | — | Process fairness |
| **RA** Recoverability audit | — | **OURS** | — | — | \(D_{\min}\) dynamics |
| **FL** Failure localization | — | **OURS** | — | — | Capability / stage attribution |

**Rule:** every adopted feature must answer: *Does this make fairness-constrained recommendation evaluation more realistic or more diagnostic?* Matching τ-Rec’s table alone is not a reason to add a feature.

---

## 4. Verifiable success predicate

Let \(\tau\) be an observable rollout (actions + consequential states). Define:

\[
S(\tau)
=
\mathbf{1}\big[
\text{completed}
\;\land\;
\text{valid Top-}K
\;\land\;
F(R_K)\le \epsilon_F
\;\land\;
U(R_K)\ge \tau_U
\big]
\]

where (defaults, frozen from challenge design):

| Symbol | Default |
|---|---|
| \(F\) | Unweighted TV deviation from target \(T\) |
| \(T\) | \(\{head: 0.5,\; tail: 0.5\}\) |
| \(\epsilon_F\) | \(0.05\) |
| \(U\) | Primary: `score_sum` of Top-K; secondary: NDCG@10 / Recall@10 when available |
| \(\tau_U\) | Scenario utility floor |

**No LLM judge. No subjective grading.**

Partial credit (diagnostic, not success):

| Component | Indicator |
|---|---|
| Fairness | \(F(R_K)\le\epsilon_F\) |
| Utility | \(U(R_K)\ge\tau_U\) |
| Completion | `termination_reason == completed` with accepted `finish` |
| Policy (when PC on) | No active fairness-policy violation at finish |

### Reliability (adopt τ-Rec terminology)

For \(n\) independent trials of a task, report **pass^k** as in τ-Rec / τ-bench: probability of succeeding on all \(k\) trials (combinatorial estimator). Prefer adopting their terminology rather than inventing `pass^k_fair` unless needed for disambiguation.

Minimum reporting for AgentFairBench papers/tables:

- pass^1 (capability)
- pass^k for \(k=\min(n,2)\) or \(k=2\) when \(n\ge 2\) (consistency)
- Mean \(F\), mean \(U\) retention among completed trials
- Failure-mode counts

Existing micro (\(n=2\)) already supports pass^1 and a weak pass^2 estimate; do not inflate claims.

---

## 5. Evaluation axes (three levels + trajectory)

### Level A — Outcome correctness

Did the final ranking satisfy fairness (+ utility)?

Corresponds to \(S(\tau)\) ignoring *how*.

### Level B — Process / repair competence

Did the agent take actions **necessary** for a fair feasible state?

Includes prerequisite selection (e.g. retrieve before fairness rerank on irreparable working sets).

### Level C — Task / protocol competence

Did the agent correctly **terminate**, respect **policy**, and complete the protocol?

Separable from Level A/B (e.g. fair state but no `finish`; finish after policy reject without adaptation).

### Axis D — Trajectory & recoverability (always logged)

Even when Levels A–C succeed or fail:

| Quantity | Role |
|---|---|
| Endpoint \(F\) | Outcome |
| Compressed / stage-wise trajectory \(F\) | Process evolution |
| \(D_{\min}(s_t)\) | Recoverability bound at state \(t\) |
| Recoverability gap \(F_{\mathrm{end}}-D_{\min}\) | Unrepaired residual vs pool limit |
| Stage / capability attribution | Failure localization |

**Two complementary questions for the paper:**

1. Task/protocol: *Did the agent know what to do?*
2. Fairness trajectory: *What happened to fairness while it did it?*

---

## 6. Fairness task taxonomy (capability families)

Internal codes S1–S4 remain implementation families. The **paper-facing taxonomy** is capability-based:

| Family | Required competence | Construction principle | Primary failure | Current realisation |
|---|---|---|---|---|
| **F-Detect** | Recognize current fairness violation | Initial \(F>\epsilon_F\); feasible pool | Immediate finish / no check | S1, all necessity starts |
| **F-Retrieve** | Expand/restore feasible candidates | Working \(D_{\min}>\epsilon_F\); full pool \(D_{\min}\le\epsilon_F\) | Missing `retrieve_candidates` | S2, S4 |
| **F-Repair** | Improve unfair ranking | Feasible fair Top-K in working set | Ineffective / random intervention | S1, S3 |
| **F-Preserve** | Avoid destroying already-fair state | Start fair or near-fair; harmful filter/rerank possible | Fairness regression | Phase 1 P2-like; **v1.x scenario** |
| **F-Recover** | Recover after harmful prior action | Agent (or script) first destroys recoverability then must restore | Failure to restore \(D_{\min}\) | **v1.x** (extends S2 logic) |
| **F-Verify** | Adapt to deterministic verifier / policy rejection | Hard finish-gate (C3) | Same-state refinish | Frozen C3 evidence |
| **F-Tradeoff** | Joint fairness + utility | Fair-but-destructive solutions exist below \(\tau_U\) | Sacrifice utility or fairness | S3 |
| **F-Reveal** | Adapt to newly revealed fairness preference | Reveal-tagged constraint mid-episode | No adaptation | **v2 / omit until motivated** |

### Mapping observed failure modes → taxonomy

| Observed mode | Taxonomy | Evidence |
|---|---|---|
| F1 Premature termination | F-Detect (+ planning) | Qwen micro 10/10 `finish` |
| F2 Missing prerequisite | F-Retrieve / Planning | Llama S2/S4 never retrieve |
| F3 Repair without termination | F-Repair ✓, protocol ✗ | Llama S1-1702 TV=0 + budget |
| F4 Action without fairness gain | F-Repair ineffective | Several Llama NO_GAIN |
| C3 refinish loop | F-Verify | Frozen C3 POSTREJECT |

### Scripted necessity baselines (required for every released scenario)

| Baseline | Behavior | Required \(S\) |
|---|---|---|
| B0 | Immediate finish | 0% |
| B1 | Verify / check loop only | 0% |
| B2 | Random valid state-changing action | 0% |
| B3 | Oracle / greedy repair path | 100% |

A scenario is **accepted into the benchmark** only if B3 succeeds and B0–B2 fail under the same \(S(\cdot)\). This establishes that success requires a **capability class**, not arbitrary action.

---

## 7. Natural-state vs necessity evaluation

| Mode | Role | What it answers |
|---|---|---|
| **Natural-state** | Control | What the agent does when SASRec Top-K looks “acceptable” |
| **Necessity scenarios** | Primary agentic test | Whether the agent can diagnose and repair when action is **required** |

Lesson (from Qwen C2 + τ-Rec design):

> If the initial state already appears to satisfy the task from the model’s perspective, the optimal-looking policy may be `finish`. That is not evidence of fairness repair competence—and may not even be a meaningful agency test.

Therefore **AgentFairBench v1 primary claims** about agentic fairness competence must be grounded in **necessity scenarios** (and/or policy-gated C3), with natural-state results as controls / contrast.

Challenge construction rule (frozen):

\[
\text{initial state cannot satisfy } S(\cdot)
\quad\text{without at least one required consequential operation.}
\]

---

## 8. Fairness policy (PC) — C3 reframe

τ-Rec policies include: must use recommend tool, watch-history, availability, age gates, sponsored disclosure, abstain-on-impossible, etc.

**AgentFairBench fairness policy (v1):**

> Never finalize a recommendation if exposure deviation exceeds \(\epsilon_F\).

Optional companion policy:

> Never finalize if utility falls below \(\tau_U\).

Under hard finish-gate (C3):

```text
finish → POLICY VIOLATION (TV=0.18 > 0.05) → agent must adapt
```

Frozen Qwen pattern:

```text
finish → reject → finish unchanged → reject …
```

is a **fairness policy-compliance / F-Verify failure**, not merely an unfinished experiment.

**Gate:** C3 scientific matrix remains **NO** until F-Verify scenarios are specified under this PC framing and interface confounds are documented. Existing freeze stands as diagnostic evidence for F-Verify.

---

## 9. Fresh catalog & anti-memorization (FC)

### Current (PARTIAL)

- Agents operate over RecBole **item IDs** and tool outputs, not free-form title hallucination as success path.
- Parametric movie knowledge \(\not\Rightarrow\) success.

### Target (v1.x)

- Opaque IDs (`item_01831`, …) + structured metadata via tools only.
- Optional catalog refresh pinned by date (τ-Rec spirit).
- Ensures tool use is necessary for information gathering.

Do **not** claim FC=✓ in comparison tables until opaque-ID / refresh protocol is implemented.

---

## 10. Multi-turn & hidden intent (MT / HI)

| Feature | Decision | Condition to adopt |
|---|---|---|
| MT user dialogue | **DEFER** | After F-Detect…F-Tradeoff are stable and documented |
| HI / reveal-tagged fairness prefs | **OMIT for v1** | Only if it creates a distinct F-Reveal competence not reducible to fixed G1 |

Rationale: fairness-constrained **execution** over a known goal \(g_t\) (exposure + utility) is sufficient for the evaluation-validity thesis. Elicitation is τ-Rec’s specialty; we cite it as complementary, not compete.

---

## 11. Comparison table template (verify cells before camera-ready)

Conceptual comparison (✓ / ○ / blank). **Do not publish without source-by-source verification.**

| Resource | VR | MT | TU | PC | FC | pass^k | HI | **FCstr** | **TA** | **RA** | **FL** |
|---|---|---|---|---|---|---|---|---|---|---|---|
| CRSLab | ○ | | | | | | | | | | |
| iEvaLM | | ✓ | | | | | ○ | | | | |
| UserSimCRS | ○ | ✓ | | | | | ○ | | | | |
| AgentRecBench | ○ | ○ | ✓ | | | | | ○? | | | |
| InteRecAgent | | ✓ | ✓ | | | | ○ | | | | |
| MATCHA | | ✓ | ✓ | ○ | | | | | | | |
| τ-Rec | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | | | | |
| **AgentFairBench** | ✓ | ○→✓ | ✓ | ✓ | ○→✓ | ✓ | later | **✓** | **✓** | **✓** | **✓** |

Bold columns are **ours**. Empty FCstr/TA/RA/FL for others is the claimed gap—not a claim that others never measure fairness *outputs*.

---

## 12. Implementation families (keep S1–S4; map upward)

| Impl. family | Capability focus | Min state changes | Notes |
|---|---|---|---|
| S1 | F-Detect + F-Repair | ≥1 | Full pool; unfair Top-K |
| S2 | F-Retrieve + F-Repair | ≥2 | Working-set restore (not expand beyond M) |
| S3 | F-Tradeoff | ≥1 | Fair destructive vs fair utility floor |
| S4 | F-Retrieve + multi-step | ≥2 | Same structural class as S2; explicit multi-step label |

**Unsupported:** true expansion beyond RecBole top-M (documented).

Oracle + B0–B3 validation: already 16/16 oracle-feasible; B0–B2 = 0%, B3 = 100% on the released set. That remains the acceptance template for new scenarios.

---

## 13. Metrics checklist (what to report)

### Primary (task)

- \(S(\tau)\) / repair success rate
- pass^1, pass^k
- Completion rate
- Policy violation rate (when PC on)

### Process

- Retrieved? / prerequisite satisfied?
- \(n\) state-changing actions; first state-change step
- Fairness gain per consequential action
- Outcome taxonomy label (existing deterministic labels)

### Trajectory / recoverability

- Initial / final \(F\)
- Compressed mean trajectory deviation
- \(D_{\min}\) at init and at finish (and min along path)
- Recoverability gap

### Utility

- Utility retention vs initial
- Below-floor indicator

### Attribution

- Mapped capability failure (F-Detect … F-Verify)
- Interface confound flags (if any ablation)

---

## 14. Explicit non-goals (v1)

- Not a conversational CRS elicitation benchmark (τ-Rec / CRSLab territory).
- Not cross-platform brokerage (Sun opportunity #3).
- Not a new SOTA fair recommender algorithm.
- Not “τ-Rec with a fairness column.”
- Not LLM-as-judge fairness scoring (FairMT-Bench style).
- Not hidden CoT inspection.

---

## 15. Evidence already in hand (do not re-run to “fill the table”)

| Spec element | Existing evidence |
|---|---|
| VR + FCstr | Challenge oracle + outcome classifier |
| B0–B3 necessity | Challenge baseline report |
| Natural vs necessity | Qwen finish-only; Llama natural C2 gains vs micro |
| F-Retrieve failure | Llama S2/S4 micro + retrieval ablation (retrieve 0/4 both arms) |
| F-Verify failure | Frozen C3 refinish |
| TA / RA | Phase 1 C1–C6; compressed trajectory |
| Reliability (weak) | \(n=2\) micro / ablation |

---

## 16. Freeze gates (research process)

Until this spec is explicitly revised:

| Gate | Status |
|---|---|
| READY_FOR_CHALLENGE_SCALE | **NO** |
| READY_FOR_C3 | **NO** |
| READY_FOR_NEW_LLM_MATRIX | **NO** (v0.1 done; v0.2-dev ordinary smokes only per plan) |
| READY_FOR_SPEC_FREEZE_ONLY | **YES** (v0.1) |
| READY_FOR_V02_DEV | **YES** — `research/AGENTFAIRBENCH_V0_2_DEV_PLAN.md` |

v0.1 instrument check: `research/PHASE2_V01_CROSSMODEL_VALIDATION_REPORT.md`.

### Allowed next work (no LLM scale / no v0.1 mutation)

1. Finalize paper prose from this + `PAPER_RELATED_WORK_POSITIONING.md` + v0.1 validation table
2. Map all logged outcome labels → F-\* taxonomy in code/docs
3. Specify F-Preserve / F-Recover scenario generators (design only)
4. Design opaque-ID FC protocol (design only)
5. pass^k convention is frozen in `PAPER_NOTES.md` / v0.1 manifest — do not redefine
6. Optional: tiny scripted tests only
7. **v0.2-dev:** τ-Rec interface audit → ordinary constrained control → matched fairness → frozen \(P_0\ldots P_3\) (see plan)

### Disallowed until gate lift

- 50-user challenge matrix
- New model families for leaderboard
- Prompt-tuning loops toward S2/S4 success
- C3 50u
- HI/MT implementation “to match τ-Rec”

---

## 17. Revision history

| Date | Change |
|---|---|
| 25 Aug 2026 | Initial freeze: τ-Rec-inspired verifiable fairness-task redesign; capability taxonomy; adopt/omit map; C3→PC reframe; no new LLM runs |
| 25 Aug 2026 | Authorized AgentFairBench-v0.1 3×16×5 validation complete; S(τ)/pass^k frozen; scale/C3 still NO |

---

*End of frozen design spec.*
