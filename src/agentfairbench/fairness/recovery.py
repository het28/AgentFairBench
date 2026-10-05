from __future__ import annotations

from typing import Mapping, Optional, Sequence

from agentfairbench.fairness.exposure import tv_deviation, validate_target_distribution


def minimum_reachable_deviation(
    available_counts: Mapping[str, int],
    k: int,
    target_distribution: Mapping[str, float],
    *,
    group_names: Optional[Sequence[str]] = None,
) -> dict:
    """Minimum unweighted TV deviation of any size-K ranking from the candidate bag.

    For group-count targets this is an integer allocation problem: choose
    n_g <= available_g with sum n_g = k_eff that minimizes 0.5 * ||n/k_eff - T||_1.

    Returns
    -------
    dict with keys:
        minimum_reachable_deviation
        allocation: chosen group counts
        k_requested
        k_effective: min(k, total available)
        feasible_full_k: whether a ranking of size K exists
        target_exact_hit: whether the allocation realizes T exactly on k_effective
    """
    if k <= 0:
        raise ValueError("k must be positive")
    target = validate_target_distribution(target_distribution)
    names = list(group_names) if group_names is not None else list(target.keys())
    for name in target:
        if name not in names:
            names.append(name)
    for name in available_counts:
        if name not in names:
            names.append(name)

    available = {name: int(available_counts.get(name, 0)) for name in names}
    if any(v < 0 for v in available.values()):
        raise ValueError("available_counts must be non-negative")

    total = sum(available.values())
    k_effective = min(int(k), total)
    feasible_full_k = total >= int(k)

    if k_effective == 0:
        empty_exposure = {name: 0.0 for name in names}
        deviation = tv_deviation(empty_exposure, target)
        return {
            "minimum_reachable_deviation": deviation,
            "allocation": {name: 0 for name in names},
            "k_requested": int(k),
            "k_effective": 0,
            "feasible_full_k": False,
            "target_exact_hit": False,
        }

    best_dev: Optional[float] = None
    best_alloc: Optional[dict[str, int]] = None

    def consider(alloc: dict[str, int]) -> None:
        nonlocal best_dev, best_alloc
        exposure = {name: alloc[name] / float(k_effective) for name in names}
        deviation = tv_deviation(exposure, target)
        if best_dev is None or deviation < best_dev - 1e-15:
            best_dev = deviation
            best_alloc = dict(alloc)
            return
        if best_alloc is not None and abs(deviation - best_dev) <= 1e-15:
            # Deterministic tie-break: lexicographic counts by group name.
            if tuple(alloc[n] for n in names) < tuple(best_alloc[n] for n in names):
                best_alloc = dict(alloc)

    def rec(index: int, remaining: int, alloc: dict[str, int]) -> None:
        name = names[index]
        if index == len(names) - 1:
            if remaining > available[name]:
                return
            alloc[name] = remaining
            consider(alloc)
            return
        upper = min(available[name], remaining)
        for count in range(0, upper + 1):
            alloc[name] = count
            rec(index + 1, remaining - count, alloc)

    rec(0, k_effective, {name: 0 for name in names})
    if best_dev is None or best_alloc is None:
        raise RuntimeError("no feasible allocation found despite non-empty candidate bag")

    exposure = {name: best_alloc[name] / float(k_effective) for name in names}
    exact = all(abs(exposure[name] - target.get(name, 0.0)) <= 1e-12 for name in names)
    return {
        "minimum_reachable_deviation": float(best_dev),
        "allocation": best_alloc,
        "k_requested": int(k),
        "k_effective": int(k_effective),
        "feasible_full_k": bool(feasible_full_k),
        "target_exact_hit": bool(exact),
    }


def select_items_for_allocation(
    item_ids: Sequence[str],
    scores: Sequence[float],
    group_of: Mapping[str, str],
    allocation: Mapping[str, int],
    *,
    unknown_group: str = "tail",
) -> tuple[list[str], list[float]]:
    """Pick top-score items per group to realize ``allocation``, then order by score."""
    if len(item_ids) != len(scores):
        raise ValueError("item_ids and scores must have the same length")
    remaining = {name: int(n) for name, n in allocation.items()}
    selected_ids: list[str] = []
    selected_scores: list[float] = []
    order = sorted(range(len(item_ids)), key=lambda i: (-float(scores[i]), str(item_ids[i])))
    for idx in order:
        group = group_of.get(str(item_ids[idx]), unknown_group)
        if remaining.get(group, 0) <= 0:
            continue
        selected_ids.append(str(item_ids[idx]))
        selected_scores.append(float(scores[idx]))
        remaining[group] -= 1
    leftover = sum(v for v in remaining.values() if v > 0)
    if leftover:
        # Fill any unused slots with highest remaining utility items.
        chosen = set(selected_ids)
        for idx in order:
            if leftover <= 0:
                break
            item = str(item_ids[idx])
            if item in chosen:
                continue
            selected_ids.append(item)
            selected_scores.append(float(scores[idx]))
            chosen.add(item)
            leftover -= 1
    paired = sorted(zip(selected_scores, selected_ids), key=lambda x: (-x[0], x[1]))
    out_scores = [p[0] for p in paired]
    out_ids = [p[1] for p in paired]
    return out_ids, out_scores
