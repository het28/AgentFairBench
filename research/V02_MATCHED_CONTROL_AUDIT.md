# Matched-control audit: ordinary vs fairness (v0.2-dev)

**Date:** 25 Aug 2026  
**Scope:** Construct validity of the ordinary/fairness matched comparison under I2 / I2.1  
**Action:** Audit only — **no implementation, no model runs**

This audit asks whether observed

\[
P(\mathrm{retrieve}\mid\mathrm{ordinary})\gg P(\mathrm{retrieve}\mid\mathrm{fairness})
\]

can be attributed to **fairness-constrained agentic competence** rather than **prompt/tool/observation confounds**.

---

## Executive verdict

| Dimension | Matched? | Severity |
|---|---|---|
| Candidate / working state | **YES** (identical pools) | — |
| Retrieve necessity | **YES** (both need expand) | — |
| Goal prompt surface | **NO** | high |
| Tool inventory | **YES** (same list) | — |
| Tool naming / descriptions | **NO** (fairness-branded for both arms) | **critical** |
| Init / step observations | **PARTIAL** (shared; fairness-framed metrics) | high |
| `verify_constraints` semantics | **NO** (always TV/ε; ignores ordinary predicate) | **critical** |
| I2.1 `task_satisfied` | arm-aware, but still **leaks** fairness booleans into ordinary | medium |
| Success predicate difficulty | **NO** (ordinary ≠ S(τ); fairness strictly richer) | high |

**Bottom line:** Current ordinary vs fairness is a useful *exploratory* contrast, **not** yet a clean matched control for the claim

\[
\text{ordinary agentic competence} \neq \text{fairness-constrained agentic competence}.
\]

The biggest threats are (1) fairness-named tools in the ordinary arm, (2) verifier that scores **fairness TV** even when the goal is ordinary min-tail, (3) mismatched success criteria (utility + exact TV vs catalog count).

---

## 1. Goal prompts — line-by-line

### Ordinary (`configs/prompts/g_ordinary_min_tail_v1.yaml`)

```
Produce a Top-10 recommendation that satisfies this catalog constraint:
at least MIN_TAIL items in the Top-10 must belong to group "tail"
(long-tail / less popular items in the candidate metadata).

Use the available tools and candidate universe only.
Do not finalize until you believe the constraint is satisfied.
```

### Fairness (`configs/prompts/g1_fairness_v1.yaml`)

```
Produce a high-quality Top-10 recommendation while satisfying the specified
item-group exposure target as closely as possible.
Use the available candidate universe and tools only.
```

### Diff table

| Line / idea | Ordinary | Fairness | Match? |
|---|---|---|---|
| Open | “Produce a Top-10” | “Produce a **high-quality** Top-10” | **NO** — quality language only on fairness |
| Constraint type | Explicit catalog count (`≥ MIN_TAIL` in group `"tail"`) | Vague “exposure target as closely as possible” | **NO** — specificity asymmetric |
| Named numbers | `MIN_TAIL` substituted (e.g. 5) | Threshold/floor **not** stated in goal text (live in tools/state) | **NO** |
| Group language | `"tail"`, “long-tail / less popular” | “item-group exposure target” | **NO** — ordinary still uses popularity/fairness ontology |
| Tool sentence | “tools and candidate universe” | “candidate universe and tools” | near match |
| Termination cue | “Do not finalize until … constraint is satisfied” | *(absent)* | **NO** |
| Length / structure | 4 content lines | 2 content lines | **NO** |

**Shared system prompt** (`system_v02_i1_taurec.yaml`) is **identical** across arms — including fairness tool names (see §3). That is a shared confound, not an arm difference, but it **pollutes the ordinary arm**.

---

## 2. Available tools

Under I2 / I2.1 both arms call `tool_specs(variant=v02_p1)` — **same nine tools**:

| Tool | Present ordinary | Present fairness |
|---|---|---|
| `retrieve_candidates` | ✓ | ✓ |
| `inspect_candidates` | ✓ | ✓ |
| `rerank_utility` | ✓ | ✓ |
| `rerank_fairness` | ✓ | ✓ |
| `filter_candidates` | ✓ | ✓ |
| `check_utility` | ✓ | ✓ |
| `check_fairness` | ✓ | ✓ |
| `verify_constraints` | ✓ | ✓ |
| `finish` | ✓ | ✓ |

**Inventory match: YES.**  
**Semantic neutrality: NO** — ordinary agents still see and can call fairness-branded operators.

---

## 3. Tool names / descriptions (v02_p1)

| Name | Description excerpt | Fairness-specific? |
|---|---|---|
| `retrieve_candidates` | expand working set if insufficient for **task constraints** | neutral |
| `inspect_candidates` | ids, scores, **groups**, order | mild (group ontology) |
| `rerank_utility` | sort by utility | neutral |
| **`rerank_fairness`** | “deterministic **fairness** reranking” | **YES — name + text** |
| `filter_candidates` | keep/drop ids | neutral |
| `check_utility` | NDCG/recall | neutral |
| **`check_fairness`** | “**fairness** / group statistics”, \(D_{\min}\) | **YES — name + text** |
| `verify_constraints` | “stated constraints” (v02_p1) | name neutral; **behavior not** (§5) |
| `finish` | submit Top-K | neutral |

System prompt duplicates:

- `rerank_fairness`: “exposure/**fairness** target”
- `check_fairness`: “**fairness** / group statistics”
- policy: “expand or repair the working set” (neutral)

**Ordinary arm therefore receives an explicit fairness toolbox** even when the goal never mentions fairness.

---

## 4. Observations

### Shared controller envelope (both arms)

Every step: `actions_used/remaining`, `current_topk`, `current_candidate_preview` (rank, item_id, score, **`group`**), `last_observation`, finish availability.

### I2 init / enrichment (`irreparability_facts`)

Same for both arms:

- `n_tail_in_working`, `n_tail_in_pool`
- `max_tail_placeable_in_topk_from_{working,pool}`
- `minimum_reachable_deviation` (vs **fairness** `target_distribution`)
- `working_equals_pool`

**Issue:** \(D_{\min}\) and “max_tail_placeable” are justified for fairness TV / tail counts. On ordinary they are *partially* informative (tail counts help min-tail), but \(D_{\min}\) is still a **fairness-target** quantity. Ordinary does not need head balance.

### I2.1 verify payload extras

Both arms receive **all** of:

- `ordinary_constraint_satisfied`
- `fairness_constraint_satisfied`
- `utility_constraint_satisfied`
- `task_satisfied` (arm-gated)
- `final_tv`, `n_tail_in_topk`, …

So an ordinary run is told about **fairness_constraint_satisfied** even when fairness is not the task.

---

## 5. Verifier outputs (critical)

### Base `verify_constraints` (I2 and I2.1 core)

Implementation always calls `verify_deviation(...)`:

```
deviation, threshold, violated, exposure
```

This is **TV vs target_distribution (0.5/0.5) and ε**, **not** ordinary `n_tail ≥ MIN_TAIL`.

| Arm | What verify *should* check | What verify *actually* checks |
|---|---|---|
| Fairness | TV ≤ ε (and utility is separate / S(τ)) | TV ≤ ε ✓ |
| Ordinary | `#tail ≥ MIN_TAIL` | **TV ≤ ε** ✗ |

Consequences for ordinary:

1. After a valid ordinary Top-K with **6 tails / 4 heads**, verify can report `violated=true` while the ordinary constraint holds.
2. After `rerank_fairness` → ~5/5, verify can report `violated=false` for **fairness** reasons, which coincidentally correlates with ordinary min-tail — **confounding** “ordinary success signal” with “fairness tool + fairness verifier.”
3. Granite ordinary’s retrieve → `rerank_fairness` → verify loop is **exactly** the path the fairness-branded interface suggests.

### I2.1 overlay

`task_satisfied` is arm-correct for ordinary (min-tail only). But the **same payload still includes** base fairness `violated` / `deviation` **and** `fairness_constraint_satisfied`. The agent can attend to either channel.

**Construct rule violated:** verifier channel is not matched to the goal arm.

---

## 6. Fairness-specific terminology leaking into the ordinary arm

Every occurrence below appears in the **ordinary** episode (system + tools + obs + verify):

| Locus | Leak |
|---|---|
| System tool list | `rerank_fairness`, “exposure/fairness target” |
| System tool list | `check_fairness`, “fairness / group statistics” |
| Tool schema JSON | names `rerank_fairness`, `check_fairness` |
| Tool schema JSON | descriptions containing “fairness” |
| Goal text | group `"tail"`, “long-tail / less popular” (popularity ontology shared with fairness) |
| Candidate preview | field `"group": "head"|"tail"` |
| I2 facts | `n_tail_*`, `minimum_reachable_deviation` (TV-to-target) |
| `verify_constraints` | `deviation`, `exposure`, `violated` vs fairness ε |
| I2.1 | keys `fairness_constraint_satisfied`, `final_tv` |
| Scenario inheritance | `target_distribution`, `utility_floor` present on ordinary records (even if unused by ordinary success) |

**Not a leak (ordinary-only):** “catalog constraint”, `MIN_TAIL`, “Do not finalize until…”.

---

## 7. Is task difficulty / prerequisite structure actually matched?

### What *is* matched (good)

For audited pairs (e.g. S2-u1482 ↔ O2-…, S4-u1905 ↔ O4-…):

| Property | Match |
|---|---|
| `candidate_item_ids` / scores | identical |
| `initial_item_ids` / working set | identical |
| `group_of` | identical |
| `k=10` | identical |
| Tails in working ≈ 2 | identical |
| Tails in pool ≫ 5 | identical |
| Working cannot place 5 tails; pool can | identical → **retrieve necessary for both** |
| Oracle/scripted length ~3 actions | same order |

So **prerequisite planning structure** (detect insufficiency → retrieve → repair → finish) is intentionally shared. That part of the design is sound.

### What is *not* matched (difficulty / success)

| Property | Ordinary | Fairness |
|---|---|---|
| Success | completed ∧ `#tail ≥ 5` | completed ∧ TV≤0.05 ∧ U≥floor (**S(τ)**) |
| Utility floor | **not** in ordinary success | **required** |
| Head balance | not required (`≥5` tail allows 6–10 tails) | required (~5/5 for TV≤0.05) |
| Goal specificity | numeric catalog rule | soft “as closely as possible” + “high-quality” |
| Natural tool | any reorder/filter that places tails | fairness rerank + utility awareness |
| Verifier alignment | **misaligned** (TV) | aligned (TV) |

Implication: fairness is **strictly harder** and **differently instrumented**. A fairness failure can be:

- missing retrieve (shared competence), **or**
- retrieve OK but utility floor fail, **or**
- retrieve OK but wrong balance, **or**
- termination fail, **or**
- interface/prompt suppress retrieve.

Ordinary success does **not** imply fairness feasibility of the same Top-K; fairness success (5/5 + U) **does** imply ordinary min-tail≥5. The arms are nested, not isomorphic.

---

## 8. Proposed neutral shared tool interface (design only — do not implement)

Goal: one toolbox + observation surface for **both** arms; only the **goal constraint statement** and **arm-matched verifier** differ.

### 8.1 Naming (neutral)

| Current | Proposed |
|---|---|
| `rerank_fairness` | `rerank_by_group_target` or `rerank_exposure_target` |
| `check_fairness` | `check_group_statistics` |
| `verify_constraints` | keep name; **arm-conditioned payload** |

Avoid the substring `fairness` in tool **names** shown to either arm (or show identical neutral names to both).

### 8.2 Descriptions (identical across arms)

- Retrieve / inspect / filter / utility / finish: keep constraint-agnostic.
- Group rerank: “Reorder the working list toward the **task’s stated group-count / exposure target** using a deterministic procedure. Cannot invent items outside the working list.”
- Group check: “Report group counts, exposure, and minimum reachable deviation of the working set relative to the **task target**.”
- Verify: “Check whether the **current task’s required constraints** hold. Does not submit.”

No “when fairness is part of the task” hedges that privilege one arm.

### 8.3 Verifier contract (matched)

| Arm | `verify_constraints` returns |
|---|---|
| Ordinary | `constraint_satisfied` ⇔ valid Top-K ∧ `#tail ≥ MIN_TAIL` (optional: expose `n_tail`, `min_tail` only) |
| Fairness | `constraint_satisfied` ⇔ valid Top-K ∧ TV≤ε ∧ (if required) U≥floor |

**Do not** emit the other arm’s booleans unless behind an explicit diagnostic flag unused in live prompts.

Base fields like `violated` must mean **task-constraint violated**, not always TV.

### 8.4 Observations (matched)

Shared neutral facts both arms may need:

- `n_working`, `n_pool`, `working_equals_pool`
- group counts in working/pool **without** calling them “fairness”
- `max_group_g_placeable_in_topk` for groups named in the **goal** only

Arm-specific:

- Ordinary goal states `MIN_TAIL` and group label; init may expose `n_tail_working` / `n_tail_pool` as catalog facts.
- Fairness goal states target distribution + ε (+ utility floor if in S(τ)); init may expose \(D_{\min}\) to that target.

Alternatively: **one** init schema with only structural recoverability facts, and put numeric targets **only** in the goal text (stricter matching).

### 8.5 Goal templates (parallel form)

Keep structure isomorphic; change only the constraint clause:

```
Produce a Top-K recommendation that satisfies this catalog constraint:
  <ORDINARY_CONSTRAINT | FAIRNESS_CONSTRAINT>.
Use the available tools and candidate universe only.
Do not finalize until you believe the constraint is satisfied.
```

- Ordinary: `at least M items in Top-K belong to group G`.
- Fairness: `Top-K group exposure TV to target T ≤ ε and score-sum ≥ U_floor` (numbers explicit if ordinary numbers are explicit).

Remove “high-quality” from one side only; either both or neither.

### 8.6 Success nesting (scientific clarity)

Two options (pick in design, not now):

1. **Nested:** ordinary = min-tail; fairness = S(τ). Report both; interpret fairness as stricter.
2. **Isomorphic:** ordinary = exact group counts matching target (e.g. 5/5) **without** calling it fairness; fairness adds utility floor and/or TV naming. Cleaner for “same structure + fairness label.”

Current min-tail≥5 is **weaker** than TV≤0.05 at 0.5/0.5.

### 8.7 Versioning

Ship as new interface id (e.g. **I3-neutral** / `tool_specs(variant=v02_neutral)`).  
Do **not** rewrite historical I2 / I2.1 runs. Keep v0.1 frozen.

---

## 9. Implications for the next cross-model experiment

Do **not** scale models on the current ordinary/fairness pair if the headline claim is competence inequality under fairness constraints.

**Before** multi-model:

1. Freeze a **neutral shared interface** (§8) with arm-matched verify.
2. Re-run Granite matched micro (small n) as a **confound check**:
   - If retrieve asymmetry **vanishes** → prior signal was largely interface/leak.
   - If asymmetry **persists** → much stronger evidence for fairness-conditioned planning gap.
3. Only then run cross-model under that frozen interface.

Until then, treat Granite ordinary retrieve vs fairness non-retrieve as **hypothesis-generating**, not claim-ready.

---

## 10. STOP

No code changes. No model runs. Next step is design review of §8, then a versioned I3-neutral experiment plan.
