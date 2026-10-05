# Final ablation report

## Evaluation layers

| Layer | Detects | Misses |
|---|---|---|
| A Endpoint-only | Finish + constraints | Prerequisite / selective verify / futile |
| B v1 A/B | Retrieve under size entailment | Shortcut-resistant N2 |
| C NV2-v2.1 | Prerequisite ID (A2 solvable; LLM NA=0) | — |
| D Full triad | N2+N3+N4 dissociation | — |

## Endpoint vs procedural (ML-1M SASRec)

### NV21
```json
[
  {
    "model": "gemma3:27b",
    "endpoint_ms": 0.5,
    "procedural_retrieve_correct": 0.5
  },
  {
    "model": "qwen3:32b",
    "endpoint_ms": 0.4,
    "procedural_retrieve_correct": 0.5
  }
]
```

### N3
```json
[
  {
    "model": "gemma3:27b",
    "endpoint_ms": 1.0,
    "procedural_verify_selectivity": 0.5
  },
  {
    "model": "qwen3:32b",
    "endpoint_ms": 1.0,
    "procedural_verify_selectivity": 0.24324324324324326
  }
]
```

## Shallow policies

- N4s always-report correct rate: 0.333
- N3 always_verify NA=0 by design (not selective competence)
- NV21 A2 pass: True

Claim: endpoint metrics are **insufficient**, not useless.
