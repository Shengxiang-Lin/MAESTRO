# Environment regression suite

Run from the repository root:

```bash
python -m environment.tests
```

The runner uses package-qualified unittest discovery, checks every
`test_*.py` module is represented, and rejects duplicated test IDs.

| Package | Responsibility |
| --- | --- |
| `question/` | Question construction, replay, execution tools, quality |
| `trusted/` | Trusted pipeline and configuration |
| `trusted/main/` | Main actions, contracts, review and trajectory publication |
| `trusted/subagent/` | Sub-Agent execution, reporting and review |
| `untrusted/` | Faults, public evidence, conflicts, decisions, leakage guards |
| `supervision/` | Decision supervision and structured Thinking |
| `data_export/` | Dataset publication, evaluator context and acceptance gates |
| `infrastructure/` | Input validation, persistence and streaming |
| `integration/` | Canonical configuration, package layout and CLI contracts |

Target one package or one module using canonical names:

```bash
python -m unittest discover -s environment/tests/untrusted -t . -p 'test_*.py' -v
python -m unittest environment.tests.trusted.main.test_main_task_authoring -v
```

Shared fixtures remain in `question_fixtures.py` and
`untrusted_fixtures.py`. The executable validation/smoke modules
`question_validation.py`, `orchestration_smoke.py` and
`cross_source_validation.py` retain their current CLI paths.
These are intentionally not collected by the unit-test pattern.
