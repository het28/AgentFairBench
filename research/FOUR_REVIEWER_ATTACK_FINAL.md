# Four-reviewer attack (final draft — overnight LastFM phase)

**Date:** 2026-08-27  
**Note:** Scores assume LastFM BPR scale confirms pilot (in progress). Re-score if scale diverges.

---

## Reviewer 1 — Recommender systems

**Summary:** Benchmark protocol for fairness-constrained agents with oracle A/B necessity; strong ML-1M cross-ranker evidence; LastFM early positive.

**Strengths:** Cross-ranker generalization (BPR/LightGCN/SASRec); clear protocol vs leaderboard; honest NumPy fallback disclosure.

**Weaknesses:** NumPy ≠ RecBole for LastFM; no sequential LastFM; weak SOTA ranking performance.

**Fatal?** Unlikely if NumPy limitation is explicit.

**Score:** 7/10 · Confidence 4 · Tendency: weak accept

---

## Reviewer 2 — Fairness

**Summary:** Popularity-exposure only; no demographic fairness; second construct absent.

**Strengths:** Honest terminology; train-only groups; matched ordinary/fairness.

**Weaknesses:** FAIRNESS_TASK_DIVERSITY=WEAK; 50/50 may be criticized as arbitrary (documented).

**Fatal?** Possibly for fairness venues; RecSys may accept with limitations section.

**Score:** 5.5/10 · Confidence 4 · Tendency: borderline

---

## Reviewer 3 — LLM/agent evaluation

**Summary:** Strong process vs endpoint separation; capability chain; pass^k.

**Strengths:** Frozen I3; no post-hoc scenario tuning; FEP cases documented.

**Weaknesses:** Two LLMs only; Ollama Q4 quantization.

**Score:** 7.5/10 · Confidence 4 · Tendency: accept

---

## Reviewer 4 — Benchmark/resource

**Summary:** Resource packaging PARTIAL; reproducibility checklist good; CLI incomplete.

**Strengths:** Versioned corpora; checksums; freeze manifests.

**Weaknesses:** Torch local failure; research-script-heavy UX.

**Score:** 6/10 · Confidence 3 · Tendency: borderline/weak accept

---

## Aggregate

Mean ≈ 6.5 · Main rejection risks: fairness-task diversity, LastFM ranker implementation non-RecBole, incomplete resource packaging.
