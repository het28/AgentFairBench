# M2/M3 live smoke results

**Date:** 2026-08-27  
**Status:** **NOT EXECUTED**

---

## Reason

Hard gate before controller experiment **FAILED**:

- Compressed AFD Pearson correlation with compressed trajectory TV = **0.9996** on 428 real I3 benchmark trajectories
- Reachability adjustment inactive on observed LLM paths (D_min,t ≈ 0 after first repair/retrieve)
- Running M2/M3 would risk validating a controller that optimizes a metric equivalent to existing compressed trajectory TV

---

## Planned but not run

- 144 rollouts max (2 models × 4 pressure classes × 2 bases × 3 conditions × 3 trials)
- Infrastructure smoke subset not started

---

## Tables

All `research/tables/m2_m3_*.csv` files are **empty placeholders** or **not created** — no live data.

---

## Next step if metric revised

Re-audit on corpus with sustained D_min,t > 0 during repair, or revise metric before unblocking smoke.
