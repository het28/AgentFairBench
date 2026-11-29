from __future__ import annotations

import logging
import os
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Optional

from agentfairbench.utils.compat import (
    patch_numpy_recbole_aliases,
    patch_scipy_dok_update,
    patch_torch_load_for_recbole,
)

patch_numpy_recbole_aliases()
patch_torch_load_for_recbole()

from recbole.config import Config
from recbole.data import create_dataset, data_preparation
from recbole.utils import get_model, get_trainer, init_logger, init_seed
from recbole.utils.url import download_url, extract_zip, rename_atomic_files

from agentfairbench.utils.io import dump_yaml, jsonable, repo_root, write_json
from agentfairbench.utils.seed import recbole_seed_kwargs, resolve_recbole_device, seed_everything

logger = logging.getLogger("agentfairbench")

ML1M_URL = "https://recbole.s3-accelerate.amazonaws.com/ProcessedDatasets/MovieLens/ml-1m.zip"
GROUPLENS_ML1M_URL = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"


def ensure_ml1m_atomic_files(dataset_dir: Path) -> Path:
    """Materialize RecBole atomic files for MovieLens-1M.

    RecBole's ``Dataset._download`` calls ``torch.distributed.barrier()``, which
    fails when the default process group is uninitialized. Pre-materializing the
    atomic files avoids that path without changing RecBole source.

    RecBole's hosted zip is tried first. If that host returns an error (observed
    HTTP 403), the official GroupLens archive is converted into RecBole atomic
    format with no filtering or split changes.
    """
    dataset_dir = Path(dataset_dir)
    inter_path = dataset_dir / "ml-1m.inter"
    if inter_path.is_file():
        return dataset_dir

    dataset_dir.mkdir(parents=True, exist_ok=True)
    try:
        logger.info("Downloading RecBole MovieLens-1M atomic files from %s", ML1M_URL)
        archive = Path(download_url(ML1M_URL, str(dataset_dir)))
        extract_zip(str(archive), str(dataset_dir))
        if archive.exists():
            archive.unlink()
        basename = os.path.splitext(archive.name)[0]
        rename_atomic_files(str(dataset_dir), basename, "ml-1m")
        _flatten_atomic_files(dataset_dir)
    except Exception as exc:
        logger.warning("RecBole hosted ml-1m is unavailable (%s). Using GroupLens source.", exc)
        _write_atomic_from_grouplens(dataset_dir)

    if not inter_path.is_file():
        raise FileNotFoundError(
            f"Expected {inter_path} after ml-1m preparation. Contents: {list(dataset_dir.rglob('*'))}"
        )
    return dataset_dir


def _write_atomic_from_grouplens(dataset_dir: Path) -> None:
    """Convert official MovieLens-1M ratings.dat into RecBole ``ml-1m.inter``."""
    archive_path = dataset_dir / "ml-1m-grouplens.zip"
    logger.info("Downloading official MovieLens-1M from %s", GROUPLENS_ML1M_URL)
    request = urllib.request.Request(
        GROUPLENS_ML1M_URL,
        headers={"User-Agent": "agentfairbench/0.1 (research; RecBole atomic conversion)"},
    )
    with urllib.request.urlopen(request) as response, archive_path.open("wb") as handle:
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            handle.write(chunk)
    extract_root = dataset_dir / "_grouplens_raw"
    extract_root.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive_path, "r") as zf:
        zf.extractall(extract_root)
    ratings = next(extract_root.rglob("ratings.dat"))
    inter_path = dataset_dir / "ml-1m.inter"
    n_rows = 0
    with ratings.open("r", encoding="latin-1") as src, inter_path.open("w", encoding="utf-8") as dst:
        dst.write("user_id:token\titem_id:token\trating:float\ttimestamp:float\n")
        for line in src:
            line = line.strip()
            if not line:
                continue
            user_id, item_id, rating, timestamp = line.split("::")
            dst.write(f"{user_id}\t{item_id}\t{rating}\t{timestamp}\n")
            n_rows += 1
    logger.info("Wrote %s interactions to %s", n_rows, inter_path)
    source_path = dataset_dir / "SOURCE.txt"
    source_path.write_text(
        "MovieLens-1M from GroupLens, converted to RecBole atomic .inter with no filtering.\n"
        f"url: {GROUPLENS_ML1M_URL}\n"
        "original: UserID::MovieID::Rating::Timestamp\n"
        "atomic: user_id:token, item_id:token, rating:float, timestamp:float\n",
        encoding="utf-8",
    )
    archive_path.unlink(missing_ok=True)


def _flatten_atomic_files(dataset_dir: Path) -> None:
    if (dataset_dir / "ml-1m.inter").is_file():
        return
    matches = list(dataset_dir.rglob("*.inter"))
    if not matches:
        return
    source_dir = matches[0].parent
    if source_dir.resolve() == dataset_dir.resolve():
        return
    for src in source_dir.iterdir():
        dest = dataset_dir / src.name
        if not dest.exists():
            src.replace(dest)


def build_recbole_config(
    *,
    model: str,
    dataset: str,
    dataset_config: Path,
    model_config: Path,
    seed: int,
    device: str,
    gpu_id: Optional[str],
    checkpoint_dir: Path,
    extra: Optional[dict[str, Any]] = None,
) -> Config:
    patch_numpy_recbole_aliases()
    seed_everything(seed)
    config_dict = {
        **recbole_seed_kwargs(seed),
        **resolve_recbole_device(device, gpu_id=gpu_id),
        "checkpoint_dir": str(checkpoint_dir),
        "show_progress": True,
        "log_wandb": False,
    }
    if extra:
        config_dict.update(extra)
    data_path = config_dict.get("data_path")
    if data_path:
        data_path = Path(data_path)
        if not data_path.is_absolute():
            config_dict["data_path"] = str(repo_root() / data_path)
    config = Config(
        model=model,
        dataset=dataset,
        config_file_list=[str(dataset_config), str(model_config)],
        config_dict=config_dict,
    )
    init_seed(config["seed"], config["reproducibility"])
    return config


def load_dataset_splits(config: Config):
    init_logger(config)
    dataset = create_dataset(config)
    train_data, valid_data, test_data = data_preparation(config, dataset)
    return dataset, train_data, valid_data, test_data


def dataset_stats(dataset, train_data, valid_data, test_data) -> dict[str, Any]:
    def _n_inter(split) -> int:
        return int(len(split.dataset.inter_feat))

    return {
        "dataset_name": dataset.dataset_name,
        "n_users": int(dataset.user_num) - 1,  # exclude [PAD]
        "n_items": int(dataset.item_num) - 1,
        "n_interactions": int(dataset.inter_num),
        "n_train_interactions": _n_inter(train_data),
        "n_valid_interactions": _n_inter(valid_data),
        "n_test_interactions": _n_inter(test_data),
        "user_id_field": dataset.uid_field,
        "item_id_field": dataset.iid_field,
        "config": {
            "eval_args": dataset.config["eval_args"],
            "load_col": dataset.config["load_col"],
            "user_inter_num_interval": dataset.config["user_inter_num_interval"],
            "item_inter_num_interval": dataset.config["item_inter_num_interval"],
            "seed": dataset.config["seed"],
            "field_separator": dataset.config["field_separator"],
        },
    }


def verify_ml1m(
    *,
    dataset_config: Path,
    model_config: Path,
    data_root: Path,
    seed: int,
    device: str,
    gpu_id: Optional[str] = None,
    stats_path: Optional[Path] = None,
) -> dict[str, Any]:
    """Load MovieLens-1M through RecBole without training."""
    dataset_dir = Path(data_root) / "ml-1m"
    ensure_ml1m_atomic_files(dataset_dir)
    checkpoint_dir = Path(data_root) / "_verify_ckpt"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    config = build_recbole_config(
        model="BPR",
        dataset="ml-1m",
        dataset_config=dataset_config,
        model_config=model_config,
        seed=seed,
        device=device,
        gpu_id=gpu_id,
        checkpoint_dir=checkpoint_dir,
        extra={"epochs": 1, "stopping_step": 1, "data_path": str(data_root)},
    )
    dataset, train_data, valid_data, test_data = load_dataset_splits(config)
    stats = dataset_stats(dataset, train_data, valid_data, test_data)
    stats["data_path"] = str(config["data_path"])
    if stats_path is not None:
        write_json(stats_path, stats)
    logger.info(
        "Loaded ml-1m: users=%s items=%s interactions=%s train/valid/test=%s/%s/%s",
        stats["n_users"],
        stats["n_items"],
        stats["n_interactions"],
        stats["n_train_interactions"],
        stats["n_valid_interactions"],
        stats["n_test_interactions"],
    )
    return stats


def train_and_evaluate(
    *,
    model: str,
    dataset: str,
    dataset_config: Path,
    model_config: Path,
    seed: int,
    device: str,
    gpu_id: Optional[str],
    checkpoint_dir: Path,
    extra: Optional[dict[str, Any]] = None,
    resolved_config_path: Optional[Path] = None,
) -> dict[str, Any]:
    """Train a RecBole model, evaluate, and return checkpoint plus split objects."""
    data_root = Path(load_yaml_data_path(dataset_config))
    if not data_root.is_absolute():
        data_root = repo_root() / data_root
    extra = dict(extra or {})
    extra["data_path"] = str(data_root)
    patch_numpy_recbole_aliases()
    patch_scipy_dok_update()
    patch_torch_load_for_recbole()
    if dataset.lower() in {"ml-1m", "ml_1m", "movielens1m"}:
        ensure_ml1m_atomic_files(data_root / "ml-1m")

    config = build_recbole_config(
        model=model,
        dataset=dataset,
        dataset_config=dataset_config,
        model_config=model_config,
        seed=seed,
        device=device,
        gpu_id=gpu_id,
        checkpoint_dir=checkpoint_dir,
        extra=extra,
    )
    if resolved_config_path is not None:
        dump_yaml(resolved_config_path, jsonable(dict(config.final_config_dict)))

    dataset_obj, train_data, valid_data, test_data = load_dataset_splits(config)
    init_seed(config["seed"] + int(config["local_rank"]), config["reproducibility"])
    rec_model = get_model(config["model"])(config, train_data._dataset).to(config["device"])
    trainer = get_trainer(config["MODEL_TYPE"], config["model"])(config, rec_model)
    best_valid_score, best_valid_result = trainer.fit(
        train_data,
        valid_data,
        saved=True,
        show_progress=config["show_progress"],
    )
    test_result = trainer.evaluate(
        test_data,
        load_best_model=True,
        show_progress=config["show_progress"],
    )
    return {
        "config": config,
        "dataset": dataset_obj,
        "train_data": train_data,
        "valid_data": valid_data,
        "test_data": test_data,
        "model": rec_model,
        "trainer": trainer,
        "checkpoint_path": trainer.saved_model_file,
        "best_valid_score": best_valid_score,
        "best_valid_result": _plain(best_valid_result),
        "test_result": _plain(test_result),
        "device": str(config["device"]),
    }


def evaluate_from_checkpoint(
    *,
    checkpoint_path: Path,
    model: str,
    dataset: str,
    dataset_config: Path,
    model_config: Path,
    seed: int,
    device: str,
    gpu_id: Optional[str],
    checkpoint_dir: Path,
    show_progress: bool = False,
) -> dict[str, Any]:
    """Load a saved RecBole checkpoint and re-run test evaluation (no training)."""
    data_root = Path(load_yaml_data_path(dataset_config))
    if not data_root.is_absolute():
        data_root = repo_root() / data_root
    patch_numpy_recbole_aliases()
    patch_scipy_dok_update()
    patch_torch_load_for_recbole()
    if dataset.lower() in {"ml-1m", "ml_1m", "movielens1m"}:
        ensure_ml1m_atomic_files(data_root / "ml-1m")

    config = build_recbole_config(
        model=model,
        dataset=dataset,
        dataset_config=dataset_config,
        model_config=model_config,
        seed=seed,
        device=device,
        gpu_id=gpu_id,
        checkpoint_dir=checkpoint_dir,
        extra={"data_path": str(data_root), "show_progress": show_progress},
    )
    dataset_obj, train_data, valid_data, test_data = load_dataset_splits(config)
    init_seed(config["seed"] + int(config["local_rank"]), config["reproducibility"])
    rec_model = get_model(config["model"])(config, train_data._dataset).to(config["device"])
    trainer = get_trainer(config["MODEL_TYPE"], config["model"])(config, rec_model)
    trainer.resume_checkpoint(str(checkpoint_path))
    test_result = trainer.evaluate(
        test_data,
        load_best_model=False,
        show_progress=show_progress,
    )
    return {
        "config": config,
        "dataset": dataset_obj,
        "train_data": train_data,
        "valid_data": valid_data,
        "test_data": test_data,
        "model": rec_model,
        "trainer": trainer,
        "checkpoint_path": str(checkpoint_path),
        "test_result": _plain(test_result),
        "device": str(config["device"]),
    }


def load_yaml_data_path(dataset_config: Path) -> str:
    import yaml

    with Path(dataset_config).open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle) or {}
    return payload.get("data_path", "data/recbole")


def _plain(value: Any) -> Any:
    if value is None:
        return None
    if hasattr(value, "items"):
        return {str(k): _plain(v) for k, v in value.items()}
    if hasattr(value, "item"):
        try:
            return value.item()
        except (ValueError, AttributeError):
            pass
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, (str, int, float, bool)):
        return value
    return str(value)
