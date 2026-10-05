# LastFM dataset statistics

**Dataset:** HetRec 2011 LastFM-2k
**Interactions:** 92,834 | **Users:** 1,892 | **Artists:** 17,632
**Density:** 0.002783

## Interaction / popularity quantiles

- Item popularity (interaction count) median: 1.0
- Item popularity p90/p99/max: 8.0 / 81.0 / 611
- User interactions median: 50.0

## Head/tail sensitivity

| head_fraction | head_items | tail_items | head_item_frac | head_interaction_share |
|---:|---:|---:|---:|---:|
| 0.1 | 1763 | 15869 | 0.100 | 0.700 |
| 0.2 | 3526 | 14106 | 0.200 | 0.799 |
| 0.3 | 5290 | 12342 | 0.300 | 0.849 |

Machine-readable: `research/tables/lastfm/dataset_statistics.json`

## Filtering (planned)

RecBole defaults: no k-core (`[0,inf)`). Matches ML-1M project convention.
