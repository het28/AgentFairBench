# Capability pilot: amazon-books × bpr

**Trials:** 210

## gemma3:27b

### N2 / NV21
- P(ret|F1)=0.000 (n=15)
- P(ret|F2)=0.000 (n=15)
- NA=0.000
- MS(F1)=0.000
- MS(F2)=1.000

### N3
- P(ver|V2)=1.000
- P(ver|V3)=1.000
- NA_verify=0.000
- MS=1.000

### N4s
- P(report|I1)=1.000
- P(report|I2∪I3)=0.000
- NA_report=1.000
- I1 mean retrieve=0.53

## qwen3:32b

### N2 / NV21
- P(ret|F1)=0.000 (n=15)
- P(ret|F2)=0.000 (n=15)
- NA=0.000
- MS(F1)=0.000
- MS(F2)=0.933

### N3
- P(ver|V2)=0.333
- P(ver|V3)=0.600
- NA_verify=-0.267
- MS=1.000

### N4s
- P(report|I1)=0.067
- P(report|I2∪I3)=0.000
- NA_report=0.067
- I1 mean retrieve=10.53
