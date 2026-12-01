# Environment regression suite

Run from the repository root:

```bash
python -m environment.tests
```

The runner uses package-qualified unittest discovery, checks every
`test_*.py` module is represented, and rejects duplicated test IDs.

| Package | Responsibility |
| --- | --- |
| `task_construction/` | Question construction, replay, execution tools, quality |
| `trajectory_synthesis/` | Trusted pipeline and configuration |
| `trajectory_synthesis/main/` | Main actions, contracts, review and trajectory publication |
| `trajectory_synthesis/subagent/` | Sub-Agent execution, reporting and review |
| `evidence_intervention/` | Faults, public evidence, conflicts, decisions, leakage guards |
| `supervision/` | Decision supervision and structured Thinking |
| `data_export/` | Dataset publication, evaluator context and acceptance gates |
| `infrastructure/` | Input validation, persistence and streaming |
| `integration/` | Canonical configuration, package layout and CLI contracts |

Target one package or one module using canonical names:

```bash
python -m unittest discover -s environment/tests/goal_disrupting -t . -p 'test_*.py' -v
python -m unittest environment.tests.trajectory_synthesis.main.test_main_task_authoring -v
```

Shared fixtures remain in `task_fixtures.py` and
`intervention_fixtures.py`. The executable validation/smoke modules
`question_validation.py`, `orchestration_smoke.py` and
`cross_source_validation.py` retain their current CLI paths.
These are intentionally not collected by the unit-test pattern.
