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
python -m unittest discover -s environment/tests/evidence_intervention -t . -p 'test_*.py' -v
python -m unittest environment.tests.trajectory_synthesis.main.test_main_task_authoring -v
```

Shared fixtures remain in `task_fixtures.py` and
`intervention_fixtures.py`. Import reusable graph/report fixtures from these
modules, not from another `test_*.py` module. Prefer a scene-only fixture
when the test does not consume reports or episodes. The deterministic
canonical case caches the accepted production replay, including reports,
turns and audits; each consumer receives an independent deep copy. Tests
of failure, custom settings and runner execution call production directly. The full runner reports
the ten slowest test methods (excluding class/module setup), without
rerunning tests. The executable validation/smoke modules
`question_validation.py` and `orchestration_smoke.py` retain their CLI paths
for CI. The independent-source II1 regression is part of the normal
`evidence_intervention/test_cross_source_corroboration.py` suite.
The streaming tests own bounded executor submission and cancellation;
the integration layout suite owns package and CLI layout assertions.
