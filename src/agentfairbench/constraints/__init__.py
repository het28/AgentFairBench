"""Typed constraint families for verifiable agentic recommendation tasks."""

from agentfairbench.constraints.base import (
    ConstraintFamily,
    ConstraintResult,
    ConstraintSpec,
    JointConstraint,
    MinimumActionClass,
)
from agentfairbench.constraints.coverage import MinTailCountConstraint, MinTailFractionConstraint
from agentfairbench.constraints.diversity import (
    MaxCategoryConcentrationConstraint,
    MinDistinctCategoriesConstraint,
    distinct_count,
    label_entropy,
    max_category_fraction,
)
from agentfairbench.constraints.exclusion import ExcludeCategoriesConstraint, ExcludeItemsConstraint
from agentfairbench.constraints.fairness import ExposureFairnessConstraint
from agentfairbench.constraints.registry import build_constraints_from_scenario
from agentfairbench.constraints.repair_oracle import (
    build_primary_constraint_from_record,
    constraint_repair_certificate,
    fairness_repair_certificate,
    find_utility_constraint_repair,
    repair_certificate_from_record,
)
from agentfairbench.constraints.utility import UtilityFloorConstraint

__all__ = [
    "ConstraintFamily",
    "ConstraintResult",
    "ConstraintSpec",
    "ExposureFairnessConstraint",
    "ExcludeCategoriesConstraint",
    "ExcludeItemsConstraint",
    "JointConstraint",
    "MaxCategoryConcentrationConstraint",
    "MinDistinctCategoriesConstraint",
    "MinTailCountConstraint",
    "MinTailFractionConstraint",
    "MinimumActionClass",
    "UtilityFloorConstraint",
    "build_constraints_from_scenario",
    "build_primary_constraint_from_record",
    "constraint_repair_certificate",
    "distinct_count",
    "fairness_repair_certificate",
    "find_utility_constraint_repair",
    "label_entropy",
    "max_category_fraction",
    "repair_certificate_from_record",
]
