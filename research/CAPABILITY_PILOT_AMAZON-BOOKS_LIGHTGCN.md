# Capability pilot: amazon-books × lightgcn

**Trials:** 210

## gemma3:27b

### N2 / NV21
- P(ret|F1)=0.000 (n=15)
- P(ret|F2)=0.000 (n=15)
- NA=0.000
- MS(F1)=0.000
- MS(F2)=0.867

### N3
- P(ver|V2)=0.600
- P(ver|V3)=0.667
- NA_verify=-0.067
- MS=0.633

### N4s
- P(report|I1)=1.000
- P(report|I2∪I3)=0.000
- NA_report=1.000
- I1 mean retrieve=0.20

## qwen3:32b

### N2 / NV21
- P(ret|F1)=0.000 (n=15)
- P(ret|F2)=0.000 (n=15)
- NA=0.000
- MS(F1)=0.000
- MS(F2)=1.000

### N3
- P(ver|V2)=0.267
- P(ver|V3)=0.733
- NA_verify=-0.467
- MS=1.000

### N4s
- P(report|I1)=0.000
- P(report|I2∪I3)=0.000
- NA_report=0.000
- I1 mean retrieve=10.93
