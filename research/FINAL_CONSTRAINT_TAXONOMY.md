# Final constraint taxonomy

**Date:** 2026-08-28

Constraint classes for benchmark-compatible evaluation. Status per dataset × constraint:

| Constraint | Description | ML-1M | LastFM | Goodreads | Amazon | Yelp |
|---|---|---|---|---|---|---|
| K1 preference/category | Category mix in Top-K | UNSUPPORTED | UNSUPPORTED | DERIVABLE | DERIVABLE | DERIVABLE |
| K2 utility floor | Score-sum ≥ floor | **AVAILABLE** | **AVAILABLE** | DERIVABLE | DERIVABLE | DERIVABLE |
| K3 diversity/coverage | Catalog coverage target | SYNTHETIC_CONTROL | SYNTHETIC_CONTROL | DERIVABLE | DERIVABLE | DERIVABLE |
| K4 novelty/exclusion | Exclude consumed items | DERIVABLE | DERIVABLE | DERIVABLE | DERIVABLE | DERIVABLE |
| K5 availability/eligibility | Item must be available | UNSUPPORTED | UNSUPPORTED | UNSUPPORTED | DERIVABLE | DERIVABLE |
| K6 exposure fairness | Popularity/provider exposure | **AVAILABLE** | **AVAILABLE** | DERIVABLE | DERIVABLE | DERIVABLE |
| K7 policy/safety | Eligibility rules | UNSUPPORTED | UNSUPPORTED | UNSUPPORTED | UNSUPPORTED | UNSUPPORTED |
| K8 temporal/revised | Changing preferences | UNSUPPORTED | UNSUPPORTED | DERIVABLE | DERIVABLE | DERIVABLE |

**Currently implemented:** K2 + K6 (joint in N1/N2 A/B tasks).

**Tier II target:** K1 or K3 on Goodreads/Amazon where metadata supports defensible groups.

Do not invent attributes. Every constraint must be computable from dataset metadata or benchmark-controlled synthetic fields.
