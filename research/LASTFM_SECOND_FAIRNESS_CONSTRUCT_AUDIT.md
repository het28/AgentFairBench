# LastFM second fairness construct audit

**Classification:** `NOT_SUPPORTED_BY_DATA`

## Investigated

- Tag-based genre/category exposure (HetRec tags)
- Artist identity beyond popularity (names only)

## Findings

- Tag assignments exist but are multi-label, sparse, user-assigned, unstable as binary Top-K exposure groups
- No canonical genre/publisher field
- Inventing clusters would manufacture diversity

## Decision

Do not manufacture a second LastFM fairness construct.

`SECOND_LASTFM_FAIRNESS_CONSTRUCT = NOT_SUPPORTED_BY_DATA`

Fairness-task diversity remains a paper limitation (honest).
