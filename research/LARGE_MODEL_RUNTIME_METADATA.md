# Large-model runtime metadata

Recorded: `2026-08-25T22:33:36.973240+00:00`

Ollama: `ollama version is 0.32.14`

Machine: `{'platform': 'macOS-26.2-arm64-arm-64bit', 'machine': 'arm64'}`

Generation defaults: `{"temperature": 0.2, "max_tokens": 512, "format": "json", "think": false}`

Reasoning policy: No CoT prompting. Thinking channel enabled only when technically required for non-empty tool JSON under Ollama. Thinking content is never stored in benchmark traces.

## `gemma3:27b`
- available: `True`
- digest: `a418f5838eaf7fe2cfe0a3046c8384b68ba43a4435542c942f9db00a5f342203`
- parameter_count: `27.4B`
- quantization: `Q4_K_M`
- family: `gemma3`
- size_bytes: `17396936941`
- context_length: `None`
- capabilities: `['completion', 'vision']`
- runtime_override: `{"think": false, "max_tokens": 512, "reason": "works under frozen think=false"}`

## `deepseek-r1:32b`
- available: `True`
- digest: `edba8017331d15236e57480eb45406c0d721db77a4cdcf234df500fc2ad3960c`
- parameter_count: `32.8B`
- quantization: `Q4_K_M`
- family: `qwen2`
- size_bytes: `19851337809`
- context_length: `131072`
- capabilities: `['tools', 'thinking', 'completion']`
- runtime_override: `{"think": true, "max_tokens": 1536, "reason": "think=false/omit empties content; think=true+512/1024 often truncates or empties before valid JSON; 1536 needed for reliable tool JSON; thinking stripped"}`

## `gpt-oss:20b`
- available: `True`
- digest: `17052f91a42e97930aa6e28a6c6c06a983e6a58dbb00434885a0cf5313e376f7`
- parameter_count: `20.9B`
- quantization: `MXFP4`
- family: `gptoss`
- size_bytes: `13793441244`
- context_length: `131072`
- capabilities: `['completion', 'tools', 'thinking']`
- runtime_override: `{"think": true, "max_tokens": 512, "reason": "think=false yields broken/empty tool JSON; think=true emits valid content; thinking stripped from traces"}`
