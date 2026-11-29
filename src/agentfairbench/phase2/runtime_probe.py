from __future__ import annotations

import importlib
import json
import shutil
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional


@dataclass
class RuntimeProbeResult:
    environment: str
    python_version: str
    platform: str
    torch_version: Optional[str]
    cuda_available: Optional[bool]
    mps_available: Optional[bool]
    gpu_name: Optional[str]
    disk_free_gb_at_cwd: Optional[float]
    llm_clients_present: list[str]
    inference_stacks_present: dict[str, bool]

    def to_jsonable(self) -> dict[str, Any]:
        d = asdict(self)
        return d


def _try_import(module: str) -> bool:
    try:
        importlib.import_module(module)
        return True
    except Exception:
        return False


def probe_runtime(*, environment: str = "local") -> RuntimeProbeResult:
    import torch

    disk = shutil.disk_usage(Path("."))
    llm_clients = []
    for name in ["openai", "anthropic", "google.generativeai", "vertexai", "google-cloud-aiplatform"]:
        if _try_import(name):
            llm_clients.append(name)

    # Keep this list small and explicit; we’ll grow it later when needed.
    inference_stacks = {
        "transformers": _try_import("transformers"),
        "vllm": _try_import("vllm"),
        "llama_cpp": _try_import("llama_cpp"),
        "llama_cpp_python": _try_import("llama_cpp_python"),
    }

    mps_available = bool(getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available())
    cuda_available = bool(torch.cuda.is_available())
    gpu_name = None
    if cuda_available and torch.cuda.device_count() > 0:
        try:
            gpu_name = torch.cuda.get_device_name(0)
        except Exception:
            gpu_name = None
    elif mps_available:
        gpu_name = "mps"

    return RuntimeProbeResult(
        environment=environment,
        python_version=sys.version,
        platform=sys.platform,
        torch_version=getattr(torch, "__version__", None),
        cuda_available=cuda_available,
        mps_available=mps_available,
        gpu_name=gpu_name,
        disk_free_gb_at_cwd=disk.free / (1024**3),
        llm_clients_present=llm_clients,
        inference_stacks_present=inference_stacks,
    )


def main(argv: Optional[list[str]] = None) -> int:
    environment = "local"
    if argv and len(argv) > 0:
        environment = argv[0]

    result = probe_runtime(environment=environment)
    out_path = Path("research/phase2_runtime_probe.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result.to_jsonable(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote runtime probe → {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

