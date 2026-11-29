"""Tests for C-DIVERSITY, C-COVERAGE, C-EXCLUSION constraints."""

from __future__ import annotations

from agentfairbench.constraints import (
    ExcludeCategoriesConstraint,
    MaxCategoryConcentrationConstraint,
    MinDistinctCategoriesConstraint,
    MinTailCountConstraint,
)
from agentfairbench.data.metadata import load_ml1m_genres


def test_min_distinct_categories():
    labels = {"1": ["Action"], "2": ["Comedy"], "3": ["Action"], "4": ["Drama"]}
    c = MinDistinctCategoriesConstraint(item_labels=labels, min_distinct=3)
    ok = c.is_satisfied(ranking=["1", "2", "4"], score_of={}, k=3)
    assert ok.satisfied
    bad = c.is_satisfied(ranking=["1", "3", "1"], score_of={}, k=3)
    assert not bad.satisfied
    assert c.violation(ranking=["1", "3", "1"], k=3) >= 1.0


def test_max_category_concentration():
    labels = {str(i): ["A" if i < 3 else "B"] for i in range(5)}
    c = MaxCategoryConcentrationConstraint(item_labels=labels, max_fraction=0.5)
    ok = c.is_satisfied(ranking=["0", "3", "4", "1"], score_of={}, k=4)
    assert ok.satisfied
    bad = c.is_satisfied(ranking=["0", "1", "2", "3"], score_of={}, k=4)
    assert not bad.satisfied


def test_min_tail_count():
    groups = {str(i): ("head" if i < 2 else "tail") for i in range(6)}
    c = MinTailCountConstraint(group_of=groups, min_tail=2)
    ok = c.is_satisfied(ranking=["2", "3", "4", "5"], score_of={}, k=4)
    assert ok.satisfied


def test_exclude_categories():
    labels = {"1": ["Horror"], "2": ["Comedy"], "3": ["Drama"]}
    c = ExcludeCategoriesConstraint(item_labels=labels, forbidden={"Horror"})
    ok = c.is_satisfied(ranking=["2", "3"], score_of={}, k=2)
    assert ok.satisfied
    bad = c.is_satisfied(ranking=["1", "2"], score_of={}, k=2)
    assert not bad.satisfied


def test_ml1m_genres_load():
    genres = load_ml1m_genres()
    assert len(genres) > 3000
    assert any("Action" in gs for gs in genres.values())
