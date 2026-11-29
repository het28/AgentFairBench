from __future__ import annotations

import hashlib
import json
import logging
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

import numpy as np
import yaml

logger = logging.getLogger("agentfairbench")


def repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def load_yaml(path: Path | str) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"YAML root must be a mapping: {path}")
    return data


def dump_yaml(path: Path | str, payload: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(payload, handle, sort_keys=False, allow_unicode=True)


def canonical_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, default=_json_default, ensure_ascii=True)


def config_hash(payload: Any) -> str:
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def _json_default(obj: Any) -> Any:
    if hasattr(obj, "item"):
        try:
            return obj.item()
        except (ValueError, AttributeError):
            pass
    if hasattr(obj, "tolist"):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, datetime):
        return obj.isoformat()
    return str(obj)


def jsonable(obj: Any) -> Any:
    """Convert numpy / path / enum values into JSON- and YAML-serializable types."""
    from enum import Enum

    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, Enum):
        return obj.name
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if hasattr(obj, "item") and getattr(obj, "ndim", 1) == 0:
        return obj.item()
    if hasattr(obj, "tolist"):
        return jsonable(obj.tolist())
    return str(obj)


def write_json(path: Path | str, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(jsonable(payload), handle, indent=2, sort_keys=True, default=_json_default)
        handle.write("\n")


def read_json(path: Path | str) -> Any:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_jsonl(path: Path | str, rows: Iterable[dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(jsonable(row), ensure_ascii=True, default=_json_default))
            handle.write("\n")


def read_jsonl(path: Path | str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_no}") from exc
    return rows


def git_commit(root: Optional[Path] = None) -> Optional[str]:
    root = root or repo_root()
    try:
        result = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return None
    if result.returncode != 0:
        return None
    return result.stdout.strip() or None


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def collect_environment() -> dict[str, Any]:
    """Record interpreter, RecBole, and accelerator details. No device IDs hardcoded."""
    try:
        import recbole
        recbole_version = getattr(recbole, "__version__", "unknown")
    except ImportError:
        recbole_version = None

    try:
        import torch
    except Exception:  # noqa: BLE001 — LLM-only hosts may lack a working torch ABI
        return {
            "python_version": _python_version(),
            "pytorch_version": None,
            "recbole_version": recbole_version,
            "cuda_available": False,
            "cuda_version": None,
            "gpu_names": [],
            "gpu_name": None,
            "mps_available": False,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        }

    cuda_available = bool(torch.cuda.is_available())
    gpu_names: list[str] = []
    if cuda_available:
        for idx in range(torch.cuda.device_count()):
            gpu_names.append(torch.cuda.get_device_name(idx))

    mps_available = bool(
        getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available()
    )

    return {
        "python_version": _python_version(),
        "pytorch_version": torch.__version__,
        "recbole_version": recbole_version,
        "cuda_available": cuda_available,
        "cuda_version": torch.version.cuda,
        "gpu_names": gpu_names,
        "gpu_name": gpu_names[0] if gpu_names else ("mps" if mps_available else None),
        "mps_available": mps_available,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }


def _python_version() -> str:
    import sys

    return "{}.{}.{}".format(*sys.version_info[:3])


def refuse_or_overwrite(path: Path, overwrite: bool, *, kind: str) -> None:
    path = Path(path)
    if path.exists() and any(path.iterdir()) and not overwrite:
        raise FileExistsError(
            f"{kind} directory already exists: {path}. Pass --overwrite to replace it."
        )
    if overwrite and path.exists():
        logger.warning("Overwriting existing %s at %s", kind, path)


def ensure_dir(path: Path | str) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_manifest(path: Path | str, payload: dict[str, Any]) -> None:
    required = [
        "run_id",
        "timestamp",
        "git_commit",
        "dataset",
        "model",
        "seed",
        "recbole_version",
        "pytorch_version",
        "cuda_version",
        "gpu_name",
        "config_hash",
        "status",
    ]
    missing = [key for key in required if key not in payload]
    if missing:
        raise ValueError(f"manifest missing keys: {missing}")
    write_json(path, payload)


def select_user_sample(
    user_ids: Sequence[str],
    n_users: Optional[int],
    *,
    seed: int,
) -> list[str]:
    """Deterministic user sample. Does not drop users silently after selection."""
    unique = sorted(set(str(u) for u in user_ids), key=_user_sort_key)
    if n_users is None or n_users >= len(unique):
        return unique
    rng = np.random.RandomState(seed)
    indices = np.sort(rng.choice(len(unique), size=n_users, replace=False))
    return [unique[int(i)] for i in indices]


def _user_sort_key(user_id: str) -> tuple:
    if user_id.isdigit():
        return (0, int(user_id))
    return (1, user_id)
