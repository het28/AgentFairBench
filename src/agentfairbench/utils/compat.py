"""Compatibility shims for RecBole 1.2 on newer NumPy/SciPy/PyTorch.

These patch the installed libraries. RecBole source is not forked.
Import this module before importing recbole.
"""

from __future__ import annotations

import logging
import os

# RecBole checkpoints include Config objects. PyTorch 2.6+ defaults torch.load
# to weights_only=True, which cannot unpickle those files.
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

logger = logging.getLogger("agentfairbench")


def _numpy_has(np_mod, name: str) -> bool:
    try:
        getattr(np_mod, name)
        return True
    except AttributeError:
        return False


def patch_numpy_recbole_aliases() -> None:
    """Restore names RecBole 1.2 and some SciPy builds still read."""
    import numpy as np

    aliases = {
        "bool_": bool,
        "int_": np.int64,
        "float_": np.float64,
        "complex_": np.complex128,
        "object_": object,
        "str_": str,
        "unicode_": str,
        "long": np.int64,
        "ulong": np.uint64,
    }
    restored = []
    for name, value in aliases.items():
        if not _numpy_has(np, name):
            setattr(np, name, value)
            restored.append(name)
    if restored:
        logger.info("Patched NumPy aliases (NumPy %s): %s", np.__version__, restored)


def patch_scipy_dok_update() -> None:
    """RecBole LightGCN calls ``dok_matrix._update``, removed in SciPy 1.13+."""
    import scipy
    import scipy.sparse as sp

    if hasattr(sp.dok_matrix, "_update"):
        return

    def _update(self, data_dict):
        for key, value in data_dict.items():
            self[key] = value

    sp.dok_matrix._update = _update  # type: ignore[attr-defined]
    logger.info("Patched scipy.sparse.dok_matrix._update (SciPy %s)", scipy.__version__)


def patch_torch_load_for_recbole() -> None:
    """Make RecBole checkpoint loading work on PyTorch 2.6+."""
    import torch

    if getattr(torch.load, "_agentfairbench_patched", False):
        return

    original_load = torch.load

    def _load(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return original_load(*args, **kwargs)

    _load._agentfairbench_patched = True  # type: ignore[attr-defined]
    torch.load = _load
    logger.info("Patched torch.load(weights_only=False) for RecBole checkpoints (torch %s)", torch.__version__)


patch_numpy_recbole_aliases()
try:
    patch_torch_load_for_recbole()
except Exception as exc:  # noqa: BLE001 — allow LLM-only runs when torch ABI is broken
    logger.warning("Skipping torch.load RecBole patch (torch unavailable): %s", exc)
