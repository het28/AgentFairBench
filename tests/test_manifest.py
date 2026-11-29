from __future__ import annotations

from pathlib import Path

from agentfairbench.utils.io import collect_environment, config_hash, utc_now_iso, write_manifest


def test_manifest_roundtrip(tmp_path: Path):
    env = collect_environment()
    payload = {
        "run_id": "demo",
        "timestamp": utc_now_iso(),
        "git_commit": None,
        "dataset": "ml-1m",
        "model": "BPR",
        "seed": 42,
        "recbole_version": env["recbole_version"],
        "pytorch_version": env["pytorch_version"],
        "cuda_version": env["cuda_version"],
        "gpu_name": env["gpu_name"],
        "config_hash": config_hash({"seed": 42, "model": "BPR"}),
        "status": "completed",
    }
    path = tmp_path / "manifest.json"
    write_manifest(path, payload)
    text = path.read_text(encoding="utf-8")
    assert '"run_id": "demo"' in text
    assert payload["config_hash"] == config_hash({"model": "BPR", "seed": 42})


def test_manifest_rejects_missing_keys(tmp_path: Path):
    try:
        write_manifest(tmp_path / "m.json", {"run_id": "x"})
    except ValueError as exc:
        assert "missing keys" in str(exc)
    else:
        raise AssertionError("expected ValueError")
