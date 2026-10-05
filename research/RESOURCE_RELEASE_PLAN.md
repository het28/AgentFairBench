# Resource release plan

**Date:** 2026-08-27  
**Goal:** Publish AgentFairBench as a usable benchmark resource.

## Must ship

1. Frozen I3 interface + hashes  
2. Scenario builders (ML-1M + LastFM)  
3. Oracle / baseline validators  
4. LLM runner (resume-safe)  
5. Evaluation report scripts  
6. Example corpora + docs  

## Nice to have

- `agentfairbench` CLI entry points  
- Docker / Ollama compose  
- Public leaderboard harness  

## Classification (no mass deletion)

| Class | Examples |
|---|---|
| CORE | `src/agentfairbench/`, I3 configs |
| PAPER_EVIDENCE | `results/.../ab_diversified/`, research reports |
| RESOURCE_RELEASE | user guide, freeze manifests |
| HISTORICAL | v0.2 probes, trajectory risk negative evidence |
| DEPRECATED | superseded smoke configs |
| TEMPORARY | `__pycache__` only |

## Status

**PARTIAL** — scripts + docs exist; CLI wrapper not yet packaged as installable commands.
