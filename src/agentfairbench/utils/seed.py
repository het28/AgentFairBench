from __future__ import annotations

import os
import random
from typing import Optional

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]


def seed_everything(seed: int, *, deterministic_torch: bool = True) -> None:
    """Seed Python, NumPy, and PyTorch (and RecBole-relevant CUDA settings)."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    if torch is None:
        return
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    if deterministic_torch:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        # RecBole training uses kernels that are not covered by
        # torch.use_deterministic_algorithms(True); enabling it aborts training.


def recbole_seed_kwargs(seed: int) -> dict:
    """RecBole config keys that control its own RNG."""
    return {"seed": int(seed), "reproducibility": True}


def resolve_recbole_device(requested: str, gpu_id: Optional[str] = None) -> dict:
    """Map our device setting onto RecBole's use_gpu / gpu_id keys.

    RecBole 1.2 ignores ``use_gpu`` inside ``_init_device`` and uses CUDA iff
    ``gpu_id`` is non-empty and ``torch.cuda.is_available()``. An empty
    ``gpu_id`` is the supported way to force CPU.
    """
    requested = requested.strip().lower()
    if requested not in {"cpu", "cuda"}:
        raise ValueError(f"device must be 'cpu' or 'cuda', got {requested!r}")
    if requested == "cpu":
        return {"use_gpu": False, "gpu_id": ""}
    return {"use_gpu": True, "gpu_id": str(gpu_id if gpu_id is not None else "0")}
