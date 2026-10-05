# τ-Rec interface audit (read-only)

Date: 25 Aug 2026.  
Source: local clone `third_party/tau-rec` ← https://github.com/nbharaths/tau-rec  
License: see their LICENSE (do not vendor blindly into our package).

## Loop

```
seed agent greeting
→ user simulator states request (reveal-tagged constraints)
→ agent turn (may tool-call in a loop)
→ tool results fed back as role=tool messages
→ recommend(item_id|null) is ALWAYS terminal
→ score: constraint_score × policy_score
```

Orchestrator: `src/tau_rec/orchestrator/orchestrator.py`  
Max turns default 20. Tools execute inline; `recommend` ends the trial.

## Agent system prompt (key properties)

From `src/tau_rec/agents/litellm_agent.py` (`AGENT_SYSTEM_PROMPT_TEMPLATE`):

1. Names **every** tool in prose (not only JSON schemas).
2. Makes `recommend(...)` the **only** way to end; ACCEPTED/REJECTED text does not terminate.
3. Injects a written `<policy>...</policy>` block (`data/policy.md`).
4. Instructs natural conversation / preference elicitation.
5. Temperature 0.0 for most models; Qwen3 thinking disabled via OpenRouter extras.

## Tools (`environment/tools.py`)

| Tool | Role |
|---|---|
| `search_catalog` | Keyword search |
| `get_metadata` | Item details |
| `check_availability` | Streaming check |
| `get_user_history` | History |
| `check_content_preference` | Age-gate helper (policy-required before R/NC-17) |
| `recommend` | **Terminal** commit or abstain |

Descriptions are accurate and policy-coupled; they do **not** dump the answer key.

## Policy (`data/policy.md`)

Natural-language rules with programmatic flags: watch_history, sponsored, age_restricted, availability, single_recommendation, transparency, recommend_tool.

## Verifier

`evaluator/constraint.py`: typed catalog predicates on the recommended item.  
`evaluator/policy.py`: flag checks. Primary reward = product.

## pass^k

Same combinatorial estimator we already froze in v0.1.

## What AgentFairBench should adopt for \(I_1\) (v0.2-dev)

| Adopt | Adapt |
|---|---|
| Explicit tool list in system prompt | Our RecBole tools |
| Written policy: satisfy all task constraints before finish; finish is the only terminal | No TMDB / streaming policy |
| Tool results as observations every step | Already have |
| Deterministic constraint × policy | Ordinary \(C\) or S(τ) |
| No answer-key in prompt | Keep |

## What not to copy day-1

- User simulator / RTE (volunteer/on_ask/hidden) — later Step 4  
- TMDB catalog / LiteLLM cloud stack  
- Their exact CRS dialogue framing as our primary product  

## Contrast with our \(I_0\) (v0.1)

| | \(I_0\) (system_v2 + g1) | \(I_1\) (τ-Rec-inspired) |
|---|---|---|
| Tool list in system text | Minimal / schema-side | Explicit prose list |
| Constraint discipline | Soft “satisfy exposure target” | Explicit: do not finish until constraints believed satisfied |
| Terminal semantics | `finish` anytime | Same tool, stronger “only terminal / must use when done” |
| Policy block | None | Short RecBole policy |

Hypothesis: \(I_1\) may raise \(P(\texttt{retrieve\_candidates})\) if \(H_{\mathrm{interface}}\) holds.
