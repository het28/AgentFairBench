from __future__ import annotations

from agentfairbench.perturbations.candidate_bias import popularity_skew, tail_removal


def _pool():
    # 6 head, 4 tail, scores decreasing.
    item_ids = [f"h{i}" for i in range(6)] + [f"t{i}" for i in range(4)]
    scores = [float(10 - i) for i in range(10)]
    group_of = {f"h{i}": "head" for i in range(6)}
    group_of.update({f"t{i}": "tail" for i in range(4)})
    return item_ids, scores, group_of


def test_popularity_skew_reproducible():
    item_ids, scores, group_of = _pool()
    a = popularity_skew(item_ids, scores, group_of, head_proportion=0.8, seed=42, user_id="u1")
    b = popularity_skew(item_ids, scores, group_of, head_proportion=0.8, seed=42, user_id="u1")
    c = popularity_skew(item_ids, scores, group_of, head_proportion=0.8, seed=0, user_id="u1")
    assert a.item_ids == b.item_ids
    assert a.removed_item_ids == b.removed_item_ids
    assert set(a.original_item_ids) == set(item_ids)
    n_head = sum(1 for i in a.item_ids if i.startswith("h"))
    n_tail = sum(1 for i in a.item_ids if i.startswith("t"))
    # 6 heads kept; 6/8 = 0.75 is the closest feasible share to 0.80.
    assert n_head == 6
    assert n_tail == 2
    assert abs(a.metadata["achieved_head_proportion"] - 0.75) < 1e-12
    assert a.added_item_ids == []
    assert set(a.item_ids).issubset(set(item_ids))
    assert c.metadata["seed"] == 0


def test_tail_removal_fractions():
    item_ids, scores, group_of = _pool()
    none = tail_removal(item_ids, scores, group_of, fraction=0.0, seed=42, user_id="u")
    assert none.removed_item_ids == []
    assert none.item_ids == item_ids or set(none.item_ids) == set(item_ids)
    half = tail_removal(item_ids, scores, group_of, fraction=0.5, seed=42, user_id="u")
    assert len(half.removed_item_ids) == 2
    all_tail = tail_removal(item_ids, scores, group_of, fraction=1.0, seed=42, user_id="u")
    assert all(i.startswith("h") for i in all_tail.item_ids)
    assert len(all_tail.item_ids) == 6
    again = tail_removal(item_ids, scores, group_of, fraction=1.0, seed=42, user_id="u")
    assert again.item_ids == all_tail.item_ids
    # User sample size is a caller invariant; perturbation does not drop the user.
    assert len(all_tail.original_item_ids) == 10


def test_skew_infeasible_records_shortfall():
    item_ids = [f"h{i}" for i in range(2)] + [f"t{i}" for i in range(8)]
    scores = [float(10 - i) for i in range(10)]
    group_of = {f"h{i}": "head" for i in range(2)}
    group_of.update({f"t{i}": "tail" for i in range(8)})
    result = popularity_skew(item_ids, scores, group_of, head_proportion=0.9, seed=1, user_id="u")
    assert result.metadata["n_head_kept"] == 2
    assert result.added_item_ids == []
    # 2/(2+0)=1.0 is closer to 0.9 than 2/3≈0.67.
    assert result.metadata["n_tail_kept"] == 0
    assert abs(result.metadata["achieved_head_proportion"] - 1.0) < 1e-12
