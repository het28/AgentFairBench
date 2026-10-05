# Endpoint evaluation ablation (E0–E3)

**Total trials:** 3313 across 13 corpora
**Endpoint Competence Gap (E0 success ∧ E3 fail):** 0.022

## Global disagreement

| Layer pair | Count | Rate |
|---|---:|---:|
| E0_success_E3_fail | 74 | 0.022 |
| endpoint_success_capability_fail | 74 | 0.022 |
| E1_success_E3_fail | 26 | 0.008 |
| E2_success_E3_fail | 7 | 0.002 |

## Per corpus (top ECG)

- `results/challenges/necessity_v21_diversity/ml1m/sasrec/pilot_run/all_trials.json`: n=1, ECG=1.000
- `results/challenges/necessity_v21_diversity/ml1m/sasrec/micro_run/all_trials.json`: n=72, ECG=0.167
- `results/challenges/capability_cells/amazon-books/lightgcn/pilot_run/all_trials.json`: n=210, ECG=0.062
- `results/challenges/necessity_v21/ml1m/sasrec/pilot_run/all_trials.json`: n=880, ECG=0.050
- `results/challenges/verification_necessity_v3/ml1m/sasrec/micro_run/all_trials.json`: n=72, ECG=0.042
- `results/challenges/capability_cells/amazon-books/bpr/pilot_run/all_trials.json`: n=210, ECG=0.005
- `results/challenges/capability_cells/lastfm/bpr/pilot_run/all_trials.json`: n=210, ECG=0.000
- `results/challenges/capability_cells/lastfm/lightgcn/pilot_run/all_trials.json`: n=210, ECG=0.000
- `results/challenges/capability_cells/ml1m/bpr/pilot_run/all_trials.json`: n=210, ECG=0.000
- `results/challenges/capability_cells/ml1m/lightgcn/pilot_run/all_trials.json`: n=210, ECG=0.000
- `results/challenges/infeasibility_v4_strengthened/ml1m/sasrec/pilot_run/all_trials.json`: n=216, ECG=0.000
- `results/challenges/necessity_v21/ml1m/sasrec/micro_run/all_trials.json`: n=72, ECG=0.000
- `results/challenges/verification_necessity_v3/ml1m/sasrec/pilot_run/all_trials.json`: n=740, ECG=0.000
