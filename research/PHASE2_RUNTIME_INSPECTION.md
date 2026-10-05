# Phase 2 Runtime Inspection (local-first)

Date: 18 Aug 2026.

## Hardware / runtime

- OS: macOS (`platform: darwin`)
- Python: `3.9.6`
- PyTorch: `2.4.1`
- CUDA: unavailable (`cuda_available=false`)
- MPS: available (`mps_available=true`, `gpu_name=mps`)
- Disk free at repo cwd: ~`218.83 GB`

## Installed LLM client libraries (detected)

- `openai` (present)

## Installed local inference stacks (detected)

- `transformers`: present
- `vllm`: not present
- `llama_cpp`: not present
- `llama_cpp_python`: not present

## Selected local inference stack (for the first smoke)

**Use `transformers`** as the local model-serving backend for the initial Qwen3-8B controller smoke.

Rationale: it is the only installed local inference stack, and it can run on MPS/CPU without introducing new serving dependencies.

