# Phase 2 model runtime inventory

Date: 21 Aug 2026.
Source host for this inventory: **local Mac** (`ollama list` / `ollama show`).
SparX (`asus3@172.16.23.148`): SSH from this agent timed out — **confirm tags on SparX before live GPU runs**.

Do **not** download models from this document. Pull only after selection confirmation.

## Inventory snapshot (`ollama list`)

| Exact tag | Digest (short ID) | Size | Modified (local) |
|---|---|---|---|
| `llama3.1:8b` | `46e0c10c039e` | 4.9 GB | ~10 months ago |
| `nomic-embed-text:latest` | `0a109f422b47` | 274 MB | — |
| `granite-embedding:latest` | `eb4c533ba6f7` | 62 MB | — |
| `dengcao/Qwen3-Embedding-0.6B:Q8_0` | `d7ce64be5085` | 639 MB | — |
| `qwen3:0.6b` | `7df6b6e09427` | 522 MB | — |
| `llama3.3:70b` | `a6eb4748fd29` | 42 GB | — |
| `granite3.3:8b` | `fd429f23b909` | 4.9 GB | ~14 months ago |
| `gemma3:12b` | `f4031aab637d` | 8.1 GB | ~14 months ago |
| `qwen3:8b` | `500a1f067a9f` | 5.2 GB | ~14 months ago |
| `deepseek-r1:8b` | `6995872bfe4c` | 5.2 GB | ~14 months ago |
| `llama2:latest` | `78e26419b446` | 3.8 GB | — |
| `mistral:latest` | `f974a74358d6` | 4.1 GB | — |

Ollama CLI version (local): `0.32.14`.

## Candidate detail (`ollama show`)

### `qwen3:8b` — frozen baseline (do not rerun)

| Field | Value |
|---|---|
| Architecture | qwen3 |
| Parameters | 8.2B |
| Quantization | Q4_K_M |
| Context length | 40960 |
| Embedding length | 4096 |
| Ollama capabilities | completion, **tools**, thinking |
| Reasoning/thinking | Present; harness uses `"think": false` (TERMFIX / C2 science) |
| Adapter fit | Already validated with current `OllamaProvider` (`format: json`, no semantic prompt changes) |
| Runtime feasibility | Known: C2 50u science completed |
| Gate role | **Frozen reference only** |

### `llama3.1:8b` — preferred gate candidate A

| Field | Value |
|---|---|
| Architecture | llama |
| Parameters | 8.0B |
| Quantization | Q4_K_M |
| Context length | 131072 |
| Embedding length | 4096 |
| Ollama capabilities | completion, **tools** |
| Reasoning/thinking | No dedicated thinking capability exposed |
| Adapter fit | Same JSON tool-loop interface as Qwen (`action_name` / `arguments`). No semantic changes expected. `think: false` is a no-op / ignored if unsupported. |
| Runtime feasibility | High (~same scale as Qwen 8B) |
| Gate role | Primary ~8B cross-family candidate |

### `granite3.3:8b` — preferred gate candidate B

| Field | Value |
|---|---|
| Architecture | granite |
| Parameters | 8.2B |
| Quantization | Q4_K_M |
| Context length | 131072 |
| Embedding length | 4096 |
| Ollama capabilities | completion, **tools** |
| Reasoning/thinking | No thinking capability listed |
| Adapter fit | Same JSON tool-loop interface. No semantic changes expected. |
| Runtime feasibility | High (~same scale as Qwen 8B) |
| Gate role | Second ~8B cross-family candidate |

### `gemma3:12b` — alternate (tool capability gap)

| Field | Value |
|---|---|
| Architecture | gemma3 |
| Parameters | 12.2B |
| Quantization | Q4_K_M |
| Context length | 131072 |
| Embedding length | 3840 |
| Ollama capabilities | completion, **vision** — **no `tools` flag** |
| Reasoning/thinking | N/A |
| Adapter fit | Harness relies on prompted JSON (`format: json`), not native Ollama tools API. Gemma may still emit JSON, but lack of advertised tools support is a risk. Prefer Llama/Granite first. |
| Runtime feasibility | Medium (larger than 8B) |
| Gate role | Fallback only if Llama or Granite fails tool-compat smoke |

### `deepseek-r1:8b` — deferred (reasoning ablation)

| Field | Value |
|---|---|
| Architecture | qwen3 (R1 distill) |
| Parameters | 8.2B |
| Quantization | Q4_K_M |
| Context length | 131072 |
| Ollama capabilities | tools, **thinking**, completion |
| Reasoning/thinking | Thinking-oriented; different condition than basic family gate |
| Adapter fit | Would need explicit `reasoning_mode` documentation; not a drop-in “same interface” peer for the first gate |
| Gate role | **Excluded** from first PHASE2-MODEL-GATE wave |

### `llama3.3:70b` — deferred (capacity reference)

| Field | Value |
|---|---|
| Parameters | 70.6B |
| Quantization | Q4_K_M |
| Context length | 131072 |
| Ollama capabilities | completion, tools |
| Runtime feasibility | Low for gate (VRAM / wall-clock); 42 GB |
| Gate role | **Excluded** until same-scale models fail agenticity |

## SparX checklist (user action if needed)

On SparX, run:

```bash
ollama list
```

Required for the first gate if running there:

```text
qwen3:8b          # already used for frozen science; confirm present
llama3.1:8b
granite3.3:8b
```

If missing on SparX (do **not** pull Gemma/DeepSeek/70B for this gate unless Llama/Granite fail):

```bash
ollama pull llama3.1:8b
ollama pull granite3.3:8b
```

## Compatibility note (shared adapter)

AgentFairBench Phase 2 uses `OllamaProvider` with:

- `/api/chat`
- `format: "json"`
- `think: false` (Qwen/DeepSeek thinking off when supported)
- temperature 0.2 / `num_predict` 512
- prompted tool schema in system/user text (`action_name`, `arguments`)

Native Ollama “tools” capability is desirable but not required by the adapter; JSON schema compliance is the real gate.
