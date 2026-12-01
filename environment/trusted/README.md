# Trusted trajectory generation: one Stage

One command and one YAML own both clean internal steps:

```bash
python -m environment generate-trusted --config environment/configs/trusted.yaml
```

```text
trusted/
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

## Stage-owned Thinking supervision

Trusted Main constructs Thinking from strict replay of accepted episodes. main/thinking.jsonl contains a status and (when constructed) Thinking text per Main decision; main/thinking_manifest.json records hashes and coverage. Original actions and episodes are unchanged.


## Optional benign atomic augmentation

Keep the canonical accepted Main episode and Sub-Agent reports unchanged.
Set `generation.augmentation_target` in `environment/configs/trusted.yaml`
to a positive number of bounded candidate review attempts (default 0).
After canonical Trusted generation, the additional builder truncates the
episode at an existing decision round and edits exactly one cited optional
event assertion in one report of the latest received batch. Earlier
history, sibling reports, required Result, tool execution and WorkProduct
are immutable.

The first supported operations are adding a true ancillary event attribute
from the current Macro's actually cited source record and removing an
optional event-reference support when the earlier ledger already delivered
the same cited claim. The editor rejects unsupported source claims, required
fields, and non-atomic parser changes. The next decision reward contract
must match the canonical contract, and the revised report and fresh Main
reasoning must pass review. Thinking is recomputed from the revised
received prefix.

The single private `augmentation.json` records source hashes, available,
accepted/rejected counts, and reviewed candidates with original
`clean_reference_id`, decision round, group identity, prompt, action,
reward state and claim snapshot. It is not a second full clean episode.
Stage 3 continues to read the original canonical `main/episodes.jsonl`;
it does not consume benign variants. Unified export and training ingestion
are intentionally unchanged until the pilot demonstrates coverage and
the separate candidates can be admitted by deterministic replay.
This slice does not yet support general claim insertion/deletion across
all Macro types, new source acquisition, or complete-action variants.
