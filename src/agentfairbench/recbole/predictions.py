from __future__ import annotations

from typing import Any, Optional, Sequence

import numpy as np
import torch
from recbole.utils.case_study import full_sort_topk

from agentfairbench.utils.io import write_jsonl


def export_topk_candidates(
    *,
    model,
    dataset,
    test_data,
    k: int,
    device,
    user_internal_ids: Sequence[int],
    batch_size: int = 32,
    output_path: Optional[str] = None,
) -> list[dict[str, Any]]:
    """Export top-M scored items per user using RecBole full-sort inference.

    Item and user identifiers are RecBole *original tokens* (strings), not
    internal contiguous indices. History items are already masked by
    ``full_sort_topk``.
    """
    if k <= 0:
        raise ValueError("k must be positive")
    uid_field = dataset.uid_field
    iid_field = dataset.iid_field
    positives = _positive_items_by_internal_uid(test_data, dataset)

    rows: list[dict[str, Any]] = []
    ids = [int(u) for u in user_internal_ids]
    model.eval()
    torch_device = device if isinstance(device, torch.device) else torch.device(str(device))

    for start in range(0, len(ids), batch_size):
        batch = np.asarray(ids[start : start + batch_size], dtype=np.int64)
        topk_scores, topk_index = full_sort_topk(batch, model, test_data, k, device=torch_device)
        score_np = topk_scores.detach().cpu().numpy()
        index_np = topk_index.detach().cpu().numpy()
        for row_i, internal_uid in enumerate(batch):
            item_internal = index_np[row_i].tolist()
            item_tokens = _id2token_list(dataset, iid_field, item_internal)
            user_token = _id2token_list(dataset, uid_field, [int(internal_uid)])[0]
            pos_internal = positives.get(int(internal_uid), [])
            pos_tokens = _id2token_list(dataset, iid_field, pos_internal) if len(pos_internal) else []
            scores = [float(s) for s in score_np[row_i].tolist()]
            rows.append(
                {
                    "user_id": str(user_token),
                    "candidate_item_ids": [str(x) for x in item_tokens],
                    "scores": scores,
                    "rank": list(range(1, len(item_tokens) + 1)),
                    "test_item_ids": [str(x) for x in pos_tokens],
                    "n_candidates": len(item_tokens),
                }
            )

    if output_path is not None:
        write_jsonl(output_path, rows)
    return rows


def test_user_internal_ids(test_data, dataset) -> list[int]:
    if not getattr(test_data, "is_sequential", False):
        return [int(u) for u in test_data.uid_list.cpu().numpy().tolist()]
    uid_field = dataset.uid_field
    feat = test_data.dataset.inter_feat[uid_field]
    values = feat.numpy() if hasattr(feat, "numpy") else np.asarray(feat)
    seen = []
    seen_set = set()
    for uid in values.tolist():
        uid = int(uid)
        if uid not in seen_set:
            seen.append(uid)
            seen_set.add(uid)
    return seen


def train_item_counts(train_data, dataset) -> dict[str, int]:
    iid_field = dataset.iid_field
    feat = train_data.dataset.inter_feat[iid_field]
    values = feat.numpy() if hasattr(feat, "numpy") else np.asarray(feat)
    tokens = _id2token_list(dataset, iid_field, [int(v) for v in values.tolist()])
    pad = str(dataset.field2id_token[iid_field][0])
    counts: dict[str, int] = {}
    for token in tokens:
        token = str(token)
        if token == pad:
            continue
        counts[token] = counts.get(token, 0) + 1
    return counts


def catalog_item_tokens(dataset) -> list[str]:
    iid_field = dataset.iid_field
    tokens = list(dataset.field2id_token[iid_field])
    # index 0 is the padding token
    return [str(t) for t in tokens[1:]]


def _positive_items_by_internal_uid(test_data, dataset) -> dict[int, list[int]]:
    mapping: dict[int, list[int]] = {}
    if not getattr(test_data, "is_sequential", False):
        for uid in test_data.uid_list.cpu().numpy().tolist():
            uid = int(uid)
            tensor = test_data.uid2positive_item[uid]
            if tensor is None:
                mapping[uid] = []
            else:
                mapping[uid] = [int(x) for x in tensor.cpu().numpy().tolist()]
        return mapping
    uid_field = dataset.uid_field
    iid_field = dataset.iid_field
    feat = test_data.dataset.inter_feat
    uids = feat[uid_field].numpy().tolist()
    iids = feat[iid_field].numpy().tolist()
    for uid, iid in zip(uids, iids):
        mapping.setdefault(int(uid), []).append(int(iid))
    return mapping


def _id2token_list(dataset, field: str, internal_ids: Sequence[int]) -> list[str]:
    if len(internal_ids) == 0:
        return []
    tokens = dataset.id2token(field, np.asarray(internal_ids, dtype=np.int64))
    if isinstance(tokens, str):
        return [tokens]
    return [str(t) for t in np.asarray(tokens).reshape(-1).tolist()]
