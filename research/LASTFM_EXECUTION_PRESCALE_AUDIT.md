# LastFM execution pre-scale audit

**Date:** 2026-08-27  
**Phase:** Cross-dataset generalization

---

## Repository state (preserved)

| Item | Status |
|---|---|
| ML-1M SASRec/BPR/LightGCN A/B scale (720 rollouts) | **FROZEN — do not modify** |
| I3 tool schema hash | `ae2732a9d8501611626b8c501434d8d71fb43db7b4db91e2d14ef2128294e108` |
| I3 prompt hash (16) | `086ae72c9589c8c0` |
| Verifier | `i3_arm_matched_v1` |
| Primary LLMs | qwen3:32b, gemma3:27b |

---

## LastFM assets (this phase)

| Asset | Status |
|---|---|
| Config `configs/datasets/lastfm.yaml` | present |
| HetRec zip + conversion | **ACQUIRED** |
| `lastfm.inter` | present (checksummed) |
| Fairness construct audit | DEFENSIBLE_WITH_LIMITATIONS |
| Second fairness construct | NOT_SUPPORTED_BY_DATA |
| RecBole torch training | **BLOCKED** (local ABI/dyld) |
| NumPy BPR/LightGCN trainers | implemented as fallback |

---

## Planned run matrix (if gates pass)

| Ranker | Split | Agents | Arms | Bases | Trials | Rollouts |
|---|---|---|---|---|---|---|
| BPR (numpy) | RS RO 0.8/0.1/0.1 | Qwen32, Gemma27 | O+F | ≤6A+6B | 5 | ≤240 |
| LightGCN (numpy) | same | same | same | ≤6A+6B | 5 | ≤240 |

SASRec: **excluded** (no temporal signal).

---

## Fairness target (frozen intent)

- Groups: artist popularity head/tail, **train-only**, head_fraction=0.2  
- Target: 50/50 exposure in Top-K  
- Metric: TV ≤ ε=0.05  
- Terminology: artist-popularity exposure (not demographic)

---

## Gates

| Gate | Meaning |
|---|---|
| LASTFM_CR_R1 | Oracle A/B + baselines + arm match |
| LASTFM_CR_R2 | LLM pilot infrastructure + interpretable A/B |
| Scale | Auto if R1+R2 pass |
