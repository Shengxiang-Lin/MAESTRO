# Canonical Trajectory Synthesis

One command and one YAML own both clean internal steps:

```bash
python -m environment synthesize-trajectories --config environment/configs/trajectory_synthesis.yaml
```

```text
canonical/
  summary.json
  subagent/
    oracle/                 # private executable Macro WorkProducts
    subtasks.jsonl           # complete, independently reviewed Sub-Agent reports
    summary.json
    journal/                 # resumable per-Macro review
  main/
    episodes.jsonl           # accepted clean O1 Episodes
    main_turns.jsonl         # accepted Main decision data
    accepted_scenes.jsonl    # exact accepted Question Scene subset
    summary.json
    journal/                 # independently resumable per-round Main review
```

The two internal generators retain separate code-owned facts and task-specific
Guard checks; only the LLM transport, canonical configuration and top-level
run orchestration are shared. The Main generator cannot publish a Scene whose
Sub-Agent reports did not pass their independent review. Frozen DAG dispatch
and strict no-fallback publication remain unchanged.

See `environment/authoring/clients.py` for shared backend construction,
`subagent/README.md` for result/fact provenance, and `main/README.md`
for legal Main history and acceptance rules.

## Reasoning supervision

Trusted Main constructs Thinking from strict replay of accepted episodes. main/thinking.jsonl contains a status and (when constructed) Thinking text per Main decision; main/thinking_manifest.json records hashes and coverage. Original actions and episodes are unchanged.

Canonical trajectory generation is independent of benign intervention. See `../evidence_intervention/goal_preserving.md` for the independent goal-preserving partition.
