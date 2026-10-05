# Related Work and Positioning

Date: 25 Aug 2026.  
Status: **WORKING DRAFT** for RecSys 2027 paper framing.  
Authoritative benchmark redesign: `research/AGENTFAIRBENCH_BENCHMARK_SPEC.md`.

**Title (updated):** *Is the Recommendation Fair If the Process Wasn’t? Benchmarking Fairness-Constrained Task Execution in Agentic Recommender Systems*

Trajectory auditing remains a component (Axis D), not the whole paper. The benchmark object is **fairness-constrained task execution** with verifiable rewards.

---

## 1. Positioning statement

Agentic recommender systems are increasingly evaluated as autonomous task executors, yet fairness evaluation remains predominantly **endpoint-based**: a final Top-K is scored against an exposure or allocation target, and success is inferred from that outcome alone. This creates an **evaluation-validity gap**. A final ranking may satisfy a fairness constraint even when the agent failed to detect the violation, skipped prerequisite repair actions, inherited a favorable state from upstream retrieval, or failed to complete the constrained recommendation protocol.

**AgentFairBench** is a verifiable simulation benchmark for **fairness-constrained agentic recommendation** (τ-Rec-inspired philosophy: deterministic rewards, tools, policy, reliability—not a clone). Fairness is a first-class task constraint and evaluation dimension, not one extra column on a personalization benchmark. The contribution is not primarily a new aggregate fairness metric. It is an **evaluation methodology** that separates:

1. **Outcome correctness** — Did the final ranking satisfy the fairness constraint?
2. **Process competence** — Did the agent perform the actions necessary to reach that state?
3. **Task competence** — Did it correctly complete the entire constrained recommendation protocol?

Conventional endpoint fairness collapses these levels. AgentFairBench distinguishes them.

---

## 2. The evaluation gap in one table

| Agent | Final fairness | Repair process | Task completion | Endpoint-only verdict | AgentFairBench verdict |
|---|---|---|---|---|---|
| A | ✓ | ✓ | ✓ | Fair | Fair + competent |
| B | ✓ | ✗ | ✓ | Fair | **False positive** (inherited/lucky endpoint) |
| C | ✓ | ✗ | ✗ | Fair (if judged at last state) | **False positive** + protocol failure |

Our experimental history already contains B- and C-like behaviors rather than manufacturing them post hoc:

- **Agent B analogues:** Llama C2 endpoint gains on natural ML-1M states while challenge micro shows 0/4 retrieve on S2/S4 and Qwen finishes immediately on all scenarios.
- **Agent C analogues:** Llama S1-1702 reaches TV=0 but exhausts budget without `finish`; frozen C3 shows finish → verifier reject → finish unchanged.

---

## 3. Benchmark architecture (two axes)

AgentFairBench evaluates along two complementary axes.

### Axis 1 — Task / protocol evaluation

Did the agent know what to do, and did it complete the protocol?

Organized around four **capability families** (not a single success bit):

| Capability | Question | Example failure in our data |
|---|---|---|
| **Detection** | Can the agent recognize a constraint violation? | Immediate `finish` on unfair initial state (Qwen 10/10 micro) |
| **Planning** | Can it select prerequisite actions? | S2/S4: rerank without `retrieve_candidates` (Llama 4/4 micro) |
| **Repair** | Can it improve the recommendation state? | `STATE_CHANGED_NO_FAIRNESS_GAIN`; fair↔util loops with ΔTV≈0 |
| **Termination** | Can it complete or adapt after rejection? | S1-1702 budget at TV=0; C3 same-state refinish after verifier reject |

**Necessity scenarios** (S1–S4) test these capabilities under forced violation. Scripted baselines establish required behavior classes:

| Baseline | Behavior | Repair success |
|---|---|---|
| B0 | Immediate finish | 0% |
| B1 | Verify loop only | 0% |
| B2 | Random valid state change | 0% |
| B3 | Oracle/greedy repair | 100% |

This is **benchmark design**, not prompt engineering: B3=100% proves oracle-feasibility; B0–B2=0% proves that arbitrary or passive behavior is insufficient.

**Natural-state evaluation** (standard ML-1M/SASRec init) remains a control condition. It answers: *What does the agent normally do when the retrieved Top-K looks acceptable?* Qwen’s dominant `finish` under natural states shows why natural states alone are insufficient for agentic evaluation—the optimal-looking policy may be to accept the initial ranking.

### Axis 2 — Fairness-trajectory evaluation

Even when the task succeeds, **how did fairness evolve along the path?**

Phase 1 deterministic pipelines establish that endpoint and trajectory can diverge (C1, C5b supported). Trajectory measures—including mean trajectory TV, compressed/invariant variants, minimum reachable deviation \(D_{\min}\), and recoverability gap—answer a complementary question: whether two systems with similar endpoints took similar fairness paths, and whether downstream repair was bounded by candidate availability (C2, C3, C6 supported).

Trajectory auditing does **not** replace task/protocol evaluation. It enriches it.

---

## 4. Research narrative (paper spine)

| Block | Content | Evidence class |
|---|---|---|
| **Observation** | Endpoint fairness is insufficient to establish agent competence | Conceptual + Phase 1 endpoint/trajectory splits |
| **Methodology** | Observable trajectories, deterministic verification, recoverability, necessity scenarios, failure attribution | Benchmark spec + oracle validation |
| **Finding 1** | Endpoint/process discrepancies exist even in deterministic pipelines | C1, C5b (supported) |
| **Finding 2** | Natural-state agent evaluation can mislead: endpoint gains without required repair capability | Llama C2 50u vs challenge micro; Qwen finish-only |
| **Finding 3** | Controlled scenarios expose qualitatively different failures (F1–F4 taxonomy) | Challenge micro 20/20 |
| **Finding 4** | Observability enrichment does not necessarily fix failures | Retrieval ablation 8/8: retrieve 0/4 both arms |

Claims remain **mechanistic and conservative**. We do not claim universal LLM incapability, model superiority, or that agents cannot perform fairness repair in general.

---

## 5. Related work

### 5.1 Endpoint and exposure fairness in recommender systems

Classical fairness-aware recommendation optimizes exposure allocation across item groups—provider-side fairness, popularity bias mitigation, and accuracy–fairness trade-offs—typically scoring only the **final ranked list** or static offline allocations.

Representative directions include:

- **Exposure re-ranking and allocation** methods that post-process or jointly optimize for target exposure shares while preserving utility.
- **Scalable exposure control** (e.g., exADMM) extending collaborative filtering with fairness regularizers for industrial-scale item-side equity.
- **Lifecycle-aware and interactive fairness** work emphasizing temporal exposure dynamics rather than one-shot lists.

**Relation to AgentFairBench.** This literature provides the **fairness target and metrics** we adopt (e.g., total-variation deviation from a target head/tail distribution). It generally treats fairness as a property of the **output** or of an optimization objective, not as a **protocol-level competence** question for autonomous agents. AgentFairBench asks: given an explicit fairness constraint, did the agent *earn* a fair endpoint through competent action?

**Distinction.** We do not propose a better reranker. We evaluate whether autonomous systems can **execute** fairness-constrained recommendation tasks verifiably.

---

### 5.2 Multi-stage and system-level fairness

Recent work argues fairness must be analyzed across **compositional pipelines**—retrieval, scoring, re-ranking, serving—not isolated models. System-level frameworks show that model-level fairness does not guarantee end-user utility equity when components interact.

**Relation to AgentFairBench.** Our tool-based agent loop (retrieve → inspect → rerank → verify → finish) is explicitly multi-stage. Phase 1 recoverability results (C2, C3) show candidate-set availability bounds achievable fairness—a pipeline fact agents must respect. Challenge family S2 encodes this: repair is impossible until the working set is restored.

**Distinction.** System-level fairness papers typically analyze **deterministic pipelines** or joint optimization. We study **LLM-controlled** pipelines where stage selection is agent-chosen and may omit prerequisites. The failure mode “rerank without retrieve on an irreparable working set” is invisible to endpoint evaluation.

---

### 5.3 Fairness in LLM-based recommender systems

Surveys and recent work on LLM4Rec fairness emphasize bias sources beyond interaction logs: prompts, pretraining, decoding, explanations, and post-hoc reranking. Mitigation spans input, data, model, and reranking levels. **FairGap** (2026) introduces hidden–output decoupling in LLM recommenders via counterfactual identity probes on internal representations vs observable rankings.

**Relation to AgentFairBench.** We share the view that LLM fairness is **system-level**. Our focus differs:

| Dimension | LLM4Rec fairness / FairGap | AgentFairBench |
|---|---|---|
| Primary object | Model bias, representations, outputs | **Tool trajectory** under explicit constraints |
| Observation | Counterfactual probes, hidden states | **Observable consequential states** only (no CoT) |
| Success criterion | Output fairness / alignment | Outcome + process + protocol completion |
| Intervention | Prompting, steering, reranking | Autonomous multi-step repair |

**Distinction.** FairGap asks whether internal and external fairness align. AgentFairBench asks whether an agent **competently performed** a fairness-constrained task when the endpoint alone would suggest success.

**FairMT-Bench** evaluates multi-turn **dialogue fairness** in conversational LLMs (context understanding, interaction fairness, trade-offs). It is adjacent but not RecSys-specific and does not evaluate tool-based recommendation repair under exposure constraints.

---

### 5.4 Agentic recommender systems

A growing line integrates LLMs with domain tools—SQL/catalog retrieval, similarity search, SASRec-style rankers—forming **platform-side agentic recommenders** (e.g., InteRecAgent, MACRec, RecMind). These systems plan over tool sequences, handle conversational intent, and combine traditional recommenders with language reasoning.

**Relation to AgentFairBench.** We use the same architectural pattern: a single LLM controller over deterministic RecBole-backed tools. Our scientific question is not conversational quality or hit rate; it is **verifiable fairness task execution**.

---

### 5.5 Agentic recommendation benchmarks and simulation

Evaluation of agentic RecSys has lagged system development. Recent benchmarks address complementary gaps:

#### τ-Rec (RecSys 2026 Resource Track)

Frames conversational recommendation as a **verifiable constrained optimization** problem in a tool–agent–user loop. Uses deterministic catalog predicates, policy compliance, fresh catalog, reveal-tagged elicitation, and pass^k reliability across repeated trials. Tests preference elicitation and constrained reasoning. Explicitly rejects LLM-as-judge as inadequate for agentic recommendation.

**Overlap.** Verifiable success, multi-turn/tool-mediated interaction, simulation, policy as first-class objective, reliability, distrust of Recall@K and LLM-as-judge.

**Distinction.** τ-Rec’s predicates are catalog/task constraints (genre, price, availability, etc.), not **exposure-fairness repair** over ranked pools. It emphasizes user-side elicitation; we hold goals fixed (G1) in v1 and test platform-side fairness-constrained execution. AgentFairBench additionally contributes trajectory fairness, recoverability (\(D_{\min}\)), and fairness-specific failure localization—axes τ-Rec is not designed around.

**Adoption rule.** Borrow philosophy (VR, TU, PC, pass^k); do not clone MT/HI/FC for table parity. See `AGENTFAIRBENCH_BENCHMARK_SPEC.md` §3.

#### AgentRecBench (2025)

Provides scenario-driven evaluation (classic, evolving-interest, cold-start) with textual simulators and modular agent frameworks. Mentions fairness/ethics as future-facing principles; primary metrics remain recommendation quality and adaptation.

**Overlap.** Agentic RecSys benchmarking, simulation, multi-scenario design.

**Distinction.** AgentRecBench does not center **verifiable fairness constraints**, necessity scenarios with oracle validation, or trajectory/process fairness auditing. AgentFairBench is narrower and more diagnostic.

#### RecoWorld and related simulators

RecoWorld and similar environments emphasize **user–agent interaction loops**, retention, and RL-style policy learning in simulated feeds.

**Overlap.** Simulation as necessary early-phase methodology (cf. Sun position paper).

**Distinction.** Long-horizon engagement optimization, not fairness protocol evaluation with deterministic verifiers.

#### Position paper: RecSys in the era of autonomous agents (Sun, RecSys 2026)

Argues for a shift from implicit preference modeling to **explicit, verifiable task execution**, and from offline prediction to **protocol-level evaluation** in simulation. Warns against inheriting MovieLens-era evaluation mistakes.

**Connection we make (narrow).** AgentFairBench instantiates the protocol-level evaluation call for **fairness-constrained recommendation tasks**: explicit goal, verifiable constraints, multi-step interaction, simulation, end-to-end task completion rather than item-level accuracy alone.

**Connections we do not make.** Sun’s paper focuses heavily on **client-side procurement agents** and tripartite human–agent–platform dynamics, including **cross-platform brokerage** and **preference elicitation**. AgentFairBench currently evaluates **platform-side agentic controllers** on a single RecBole-backed pool. We do not evaluate cross-platform aggregation, adversarial metadata, or elicitation dialogue. Citing Sun supports the evaluation shift, not a claim to cover the full agentic commerce agenda.

---

### 5.6 Trajectory and process evaluation

Process fairness is under-theorized in RecSys relative to endpoint metrics. Our Phase 1 work formalizes **observable consequential trajectories** over recommendation states and shows endpoint-equivalent policies can differ in process fairness (P1 vs P3 stutter sensitivity; P0 vs P2 path differences).

Agent trajectory evaluation in ML broadly (tool-use traces, pass^k reliability) informs our protocol layer but does not specify fairness constraints.

**Distinction.** AgentFairBench contributes **fairness-specific** trajectory auditing tied to recoverability and stage localization, embedded in a **task competence** framework—not a standalone trajectory scalar.

---

## 6. Novelty boundary (summary table)

| Prior line | What they evaluate | AgentFairBench addition |
|---|---|---|
| Exposure / reranking fairness | Final list equity | Whether agents **competently achieve** equity |
| Multi-stage/system fairness | Pipeline interactions (often fixed) | **Agent-chosen** stage sequences; prerequisite failures |
| LLM4Rec fairness / FairGap | Bias mechanisms, hidden vs output | **Observable tool process** under constraints |
| FairMT-Bench | Dialogue fairness | RecSys **tool repair** under exposure goals |
| InteRecAgent / MACRec | Conversational recommendation quality | **Fairness protocol** evaluation |
| τ-Rec | Verifiable catalog constraints + elicitation | Verifiable **exposure-fairness repair** + trajectories |
| AgentRecBench | Agentic personalization scenarios | **Necessity scenarios** + B0–B3 + failure taxonomy |
| Sun (2026) position | Agenda for protocol evaluation | **Concrete fairness task benchmark** (partial instantiation) |

**One-sentence novelty.** AgentFairBench is the first verifiable simulation benchmark we are aware of that jointly evaluates **fairness outcome correctness**, **multi-step repair competence**, **protocol completion**, and **fairness-trajectory evolution** for platform-side agentic recommenders.

*(Verify “first” claim before camera-ready; τ-Rec and AgentRecBench are close neighbors on evaluation philosophy but not on fairness repair diagnostics.)*

---

## 7. What we explicitly do not claim

- A new state-of-the-art fair recommender model.
- Universal superiority or inferiority of any LLM family.
- Coverage of cross-platform brokerage or preference elicitation.
- A finalized, axiomatic trajectory fairness metric (C5 documents open aggregator design).
- Generalization beyond ML-1M / SASRec / unweighted TV without additional validation.
- That observability fixes alone resolve agentic fairness failures (Finding 4 refutes this for retrieve on S2/S4).

---

## 8. Suggested related-work paragraph (draft prose)

> Fairness in recommender systems has largely been studied at the level of final exposure allocations and offline reranking objectives. Parallel work on multi-stage and LLM-based pipelines recognizes that bias can arise across retrieval, scoring, and generation, yet evaluation still predominantly scores outputs. Recently, agentic recommender benchmarks such as τ-Rec and AgentRecBench have moved toward interactive, verifiable task evaluation in simulation, reflecting a broader shift from static accuracy metrics to protocol-level assessment. However, these resources do not treat **fairness-constrained repair** as a first-class competence: whether an autonomous agent detected a violation, selected prerequisite actions, improved the recommendation state, and completed the task protocol. AgentFairBench fills this gap with deterministic tool environments, oracle-validated necessity scenarios, recoverability analysis, and a failure taxonomy that separates outcome correctness from process and task competence. Complementarily, trajectory auditing captures how fairness evolves along observable execution paths—even when endpoints appear equivalent.

---

## 9. Suggested introduction hook (draft prose)

> Agentic recommender systems are increasingly deployed as autonomous controllers over retrieval, ranking, filtering, and verification tools. Fairness is typically reported on the final Top-K alone. We argue this endpoint-only practice creates an evaluation-validity gap: a recommendation may appear fair while the agent never detected the violation, omitted a necessary prerequisite action, inherited a favorable candidate state, or failed to terminate the task correctly. We investigate this gap with AgentFairBench, a verifiable simulation framework combining natural-state controls, oracle-validated necessity scenarios, recoverability bounds, trajectory auditing, and attributed failure modes. Experiments on deterministic pipelines show endpoint and trajectory fairness can diverge even without LLMs. Live agent studies show endpoint improvements on natural benchmark states do not imply robust repair competence under forced violations; controlled scenarios and a targeted observability ablation further separate interface confounds from planning limitations. The benchmark distinguishes agents that are fairly ranked from agents that fairly **earned** their ranking.

---

## 10. Immediate writing and research priorities

Aligned with repositioning; **not** a scale-up mandate.

1. **Freeze** capability taxonomy (Detection / Planning / Repair / Termination) and map all logged outcomes to it.
2. **Formalize** challenge protocol: scenario families, B0–B3, success definitions, claim discipline (see `CHALLENGE_SCENARIO_SPEC.md`).
3. **Small model ablation** (already partially done: Qwen vs Llama; observability ablation) to show behavioral discrimination—not leaderboard chasing.
4. **One external validity extension:** second dataset or second constraint family (not required for internal coherence).
5. **Trajectory metric note:** retain measures as Axis 2; defer axiomatic aggregation to discussion/future work unless one invariant aggregator is finalized.

**Gates (unchanged):** no challenge matrix scale-up, no C3 expansion, until benchmark/taxonomy prose is frozen.

---

## 11. BibTeX placeholders (verify before submission)

| Key | Work | Use in paper |
|---|---|---|
| `sun2026agents` | Sun, RecSys 2026 position | Evaluation shift (narrow cite) |
| `taurec2026` | τ-Rec | Verifiable agentic benchmark neighbor |
| `agentrecbench2025` | AgentRecBench | Agentic benchmark neighbor |
| `interecagent2024` | InteRecAgent | Platform-side agentic RecSys |
| `fairmtbench2025` | FairMT-Bench | Multi-turn fairness (non-RecSys) |
| `fairgap2026` | FairGap (LLM rec) | Hidden–output fairness |
| `deldjoo2026llm4rec` | LLM4Rec fairness survey | Pipeline fairness context |
| `hsu2025systemfairness` | System-level fairness | Compositional pipeline |
| `exadmm2024` | Exposure-aware ADMM | Endpoint fairness baseline literature |

---

*End of positioning draft. Cross-check all citations and “first” claims before manuscript submission.*
