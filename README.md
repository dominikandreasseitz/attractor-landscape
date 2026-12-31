# Attractor Landscape

Research repository for investigating the endogenous behavioral attractor landscape of large language models—emergent preferences, valence representations, and self-directed behavior.

## Central Research Question

> Do language models exhibit stable, internally represented behavioral preferences that emerge from their learned weights, rather than merely reflecting immediate instruction-following or autoregressive sampling dynamics?

See [PROPOSAL.md](PROPOSAL.md) for the full research proposal (*Mapping the Endogenous Behavioral Attractor Landscape of Large Language Models*, December 2026).

## Phase I Experiment Harness

The repository includes a zero-dependency core harness implementing the initial Phase I milestone (Section 5 and Section 11 of `PROPOSAL.md`), with an optional GPU backend for HuggingFace/PyTorch models.

### Layout

- `configs/smoke_test.json` — fast mock-backend sweep (`4` temperatures × `4` contexts × `5` seeds)
- `configs/milestone_phase1.json` — initial GPU milestone config (`google/gemma-2-9b-it`, `4` temperatures × `4` contexts × `50` seeds)
- `src/attractor_landscape/`
  - `schemas.py` — dataclasses for activities, steps, rollouts, and experiment configs
  - `environment.py` — controlled activity menu, initial contexts, history controls (`full`, `window`, `reset`), menu shuffling, and prompt builders
  - `runner.py` — `ModelRunner` interface, deterministic `MockModelRunner`, and lazy-import `HuggingFaceModelRunner`
  - `rollout.py` — reproducible sweep runner with constrained and free-form modes
  - `recorder.py` — crash-safe JSONL trajectory recorder and loader
  - `analysis.py` — occupancy, behavioral entropy, transition matrix, transition entropy, residence time, repeat rate, and rollout-clustered bootstrap 95% CIs
  - `cli.py` — `attractor-landscape run` / `analyze` CLI
- `tests/test_harness.py` — unit and end-to-end tests

### Quickstart (CPU Smoke Test)

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
PYTHONPATH=src python3 -m attractor_landscape.cli run --config configs/smoke_test.json
PYTHONPATH=src python3 -m attractor_landscape.cli analyze --input runs/smoke_test_mock
```

### Installing for GPU Experiments

```bash
pip install -e ".[gpu,analysis]"
attractor-landscape run --config configs/milestone_phase1.json
attractor-landscape analyze --input runs/phase1_milestone_v1
```
