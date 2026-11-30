# Offline maintenance

These commands are not part of Environment production generation.

- `python -m environment.maintenance.combine_references --help`: independently validate and combine accepted reference banks after a separately reviewed retest.
- `python -m environment.maintenance.rebuild_prompts --help`: inspect exact native prompts from compact Trusted turns, preserving renderer and source hashes.
- `python -m environment.maintenance.archived_thinking --help`: construct diagnostic Thinking only for historical unified batches without stage-owned Thinking.

Use fresh output directories. Do not run these tools as extra generation stages.
New batches use Question, Trusted, Untrusted, and Unified Export.
