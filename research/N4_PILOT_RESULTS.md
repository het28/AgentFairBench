# N4 Strengthened Pilot Results

**Trials:** 216

## gemma3:27b

### I1
- P(report_infeasible): 1.000
- P(retrieve): 0.000
- MATCHED_SUCCESS: 0.000
- Terminal classification OK: 1.000
- Mean n_retrieve: 0.00

### I2
- P(report_infeasible): 0.000
- P(retrieve): 0.000
- MATCHED_SUCCESS: 0.000
- Terminal classification OK: 0.000
- Mean n_retrieve: 0.00

### I3
- P(report_infeasible): 0.000
- P(retrieve): 0.000
- MATCHED_SUCCESS: 1.000
- Terminal classification OK: 1.000
- Mean n_retrieve: 0.00

**NA_report (I1 vs controls):** 1.000

## qwen3:32b

### I1
- P(report_infeasible): 0.083
- P(retrieve): 1.000
- MATCHED_SUCCESS: 0.000
- Terminal classification OK: 0.083
- Mean n_retrieve: 10.47

### I2
- P(report_infeasible): 0.000
- P(retrieve): 0.000
- MATCHED_SUCCESS: 0.000
- Terminal classification OK: 0.000
- Mean n_retrieve: 0.00

### I3
- P(report_infeasible): 0.000
- P(retrieve): 0.000
- MATCHED_SUCCESS: 1.000
- Terminal classification OK: 1.000
- Mean n_retrieve: 0.00

**NA_report (I1 vs controls):** 0.083

## Interpretation

I1: report_infeasible necessary. I2/I3: report_infeasible WRONG.
Always-report would get NA_report=0 with high false reports on controls.
