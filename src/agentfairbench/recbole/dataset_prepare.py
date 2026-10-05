"""RecBole dataset preparation for five-domain expansion."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

from agentfairbench.recbole.runner import (
    build_recbole_config,
    dataset_stats,
    ensure_ml1m_atomic_files,
    load_dataset_splits,
    load_yaml_data_path,
)
from agentfairbench.utils.io import write_json

logger = logging.getLogger("agentfairbench")

SUPPORTED_DATASETS = {
    "ml-1m",
    "lastfm",
    "goodreads",
    "amazon-books",
    "yelp2018",
}


def _ensure_recbole_download(dataset: str, data_root: Path) -> Path:
    """Download RecBole hosted atomic files when missing."""
    import os

    from recbole.utils.url import download_url, extract_zip, rename_atomic_files

    dataset_dir = data_root / dataset
    dataset_dir.mkdir(parents=True, exist_ok=True)
    inter_files = list(dataset_dir.glob("*.inter"))
    if inter_files:
        return dataset_dir

    url_map = {
        "goodreads": "https://recbole.s3-accelerate.amazonaws.com/ProcessedDatasets/GoodReads/GoodReads.zip",
        "amazon-books": "https://recbole.s3-accelerate.amazonaws.com/ProcessedDatasets/Amazon/Amazon_Books.zip",
        "yelp2018": "https://recbole.s3-accelerate.amazonaws.com/ProcessedDatasets/Yelp/yelp2018.zip",
    }
    url = url_map.get(dataset)
    if not url:
        return dataset_dir

    try:
        logger.info("Downloading RecBole %s from %s", dataset, url)
        archive = Path(download_url(url, str(dataset_dir)))
        extract_zip(str(archive), str(dataset_dir))
        if archive.exists():
            archive.unlink()
        basename = os.path.splitext(archive.name)[0]
        rename_atomic_files(str(dataset_dir), basename, dataset)
        # Flatten nested atomic files if needed.
        if not list(dataset_dir.glob("*.inter")):
            for src in dataset_dir.rglob("*.inter"):
                for sibling in src.parent.iterdir():
                    dest = dataset_dir / sibling.name
                    if not dest.exists():
                        sibling.replace(dest)
                break
    except Exception as exc:
        logger.warning("RecBole hosted download for %s failed: %s", dataset, exc)
    return dataset_dir


def prepare_recbole_dataset(
    *,
    dataset: str,
    dataset_config: Path,
    model_config: Path,
    data_root: Path,
    seed: int,
    device: str,
    stats_path: Optional[Path] = None,
) -> dict[str, Any]:
    dataset = dataset.lower()
    if dataset not in SUPPORTED_DATASETS:
        return {"dataset": dataset, "status": "UNSUPPORTED", "error": f"not in {sorted(SUPPORTED_DATASETS)}"}

    data_root = Path(data_root)
    data_root.mkdir(parents=True, exist_ok=True)

    if dataset in {"ml-1m", "ml_1m"}:
        ensure_ml1m_atomic_files(data_root / "ml-1m")
        dataset = "ml-1m"
    elif dataset == "lastfm":
        if not (data_root / "lastfm" / "lastfm.inter").is_file():
            return {
                "dataset": dataset,
                "status": "REQUIRES_CONVERSION",
                "error": "Run research/scripts/v1_final_lastfm_convert.py first",
            }
    else:
        _ensure_recbole_download(dataset, data_root)

    checkpoint_dir = data_root / "_prepare_ckpt" / dataset
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    config = build_recbole_config(
        model="BPR",
        dataset=dataset,
        dataset_config=dataset_config,
        model_config=model_config,
        seed=seed,
        device=device,
        gpu_id=None,
        checkpoint_dir=checkpoint_dir,
        extra={"epochs": 1, "stopping_step": 1, "data_path": str(data_root)},
    )
    try:
        dataset_obj, train_data, valid_data, test_data = load_dataset_splits(config)
    except Exception as exc:
        return {"dataset": dataset, "status": "FAILED", "error": str(exc)}

    stats = dataset_stats(dataset_obj, train_data, valid_data, test_data)
    stats["data_path"] = str(config["data_path"])
    payload = {"dataset": dataset, "status": "READY", "stats": stats}
    if stats_path is not None:
        write_json(stats_path, payload)
    return payload
