# RecSys 2027 resource release checklist

**Status:** IN_PROGRESS

## Install / smoke

- [ ] `pip install -e .`
- [ ] `pytest -q` green
- [ ] CLI entrypoints present

## Capability workflow

- [x] Generate NV2-v2.1 scenarios
- [x] Oracle + solvability ladder
- [x] Leakage audit
- [x] LLM run (micro + pilot)
- [x] N3 generate + solvability
- [ ] N3 pilot complete
- [x] N4s I1/I2/I3 generate + audit
- [ ] N4s pilot complete
- [ ] `agentfairbench report` capability summary

## Target CLI (extend without breaking)

```
agentfairbench validate --dataset ... --capability-family ...
agentfairbench generate ...
agentfairbench audit ...
agentfairbench run --agent ... --trials ... --resume
agentfairbench report ...
```

## Docs required

- [ ] Scenario schema
- [ ] Tool schema
- [ ] Reproduction instructions
- [ ] Version manifest
- [ ] License audit
