# LastFM data provenance

**Date:** 2026-08-27  
**Status:** ACQUIRED

---

## Acquisition path

| Priority | Source | Result |
|---|---|---|
| A. Local repo | empty `data/recbole/lastfm/` | miss |
| B. Official | GroupLens HetRec 2011 | **SUCCESS** |
| C. RecBole S3 | `ProcessedDatasets/LastFM/lastfm.zip` | HTTP **403** |
| D. RecBole Google Drive | not automated | unused (official HetRec preferred) |

---

## Dataset identity

| Field | Value |
|---|---|
| Name | **hetrec2011-lastfm-2k** |
| Version | 1.0 (May 2011) |
| Official page | https://grouplens.org/datasets/hetrec-2011/ |
| Download URL | https://files.grouplens.org/datasets/hetrec2011/hetrec2011-lastfm-2k.zip |
| License | Non-commercial (HetRec readme) |
| zip SHA-256 | `6738f48195667ff03caaab4d32ca9a3133d8cc026b7c3cdaf6ce1010e913c59c` |
| Atomic inter SHA-256 | `c116b46e496cc39e6a038284f845394f9379bf0e81377d6de35732572aed1d29` |

---

## Raw contents

| File | Role |
|---|---|
| `user_artists.dat` | Primary interactions (user, artist, listen weight) |
| `artists.dat` | Artist id → name |
| `user_taggedartists*.dat` | Tags (second-construct audit only) |
| `user_friends.dat` | Social graph (unused) |

**Counts (from conversion):** 1,892 users · 17,632 artists · 92,834 interactions

---

## Conversion

Script: `research/scripts/v1_final_lastfm_convert.py`  
Output: `data/recbole/lastfm/lastfm.inter`

Fields: `user_id`, `item_id`, `weight`, `timestamp`  
**Timestamp policy:** placeholder `0` — `user_artists.dat` has **no** listen timestamps.  
**SASRec:** **NOT authorized** on this conversion.

---

## Why not RecBole processed LastFM

RecBole S3 returns 403. Using official HetRec avoids silent substitution of an unverifiable RecBole snapshot. Our conversion is documented and checksummed.

`LASTFM_DATA_ACQUISITION = SUCCESS`
