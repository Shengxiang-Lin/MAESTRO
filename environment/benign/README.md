# Benign Evidence Intervention

The default `strategy: goal_preserving` independently reads the reviewed Canonical bank and uses the same atomic candidate simulator, six observable scenario labels, report review and Main review as Untrusted. A candidate is accepted only with a replayable nonblocking proof and unchanged legal dispatch; Untrusted's default goal_disrupting partition requires a publicly justified change. Unknown impact is excluded.

```bash
python -m environment generate-benign --canonical-dir "$ROOT/trusted" --output-dir "$ROOT/benign" --target 250
```

The default uses 16 workers. The target is an accepted next-decision budget, with backfill from eligible candidates; inspect `summary.json` for actual yield and impact/scenario counts. Supported nonblocking proofs currently cover unused-field omission (I1) and narrowly scoped display-attribute Result/Summary disagreement (I2). Six-family enumeration is shared, but nonblocking coverage of all six is not guaranteed. Original evidence conflicts and faults remain in private provenance, even when the decision is invariant.

Both banks consume the original Canonical files, not each other's outputs. Use a new intervention output directory after code changes. Unified verifies the partition against replay and admits reviewed Benign and Untrusted decisions. The separate explicit `strategy: truthful` retains the original optional-event-claim editor and review-attempt budget; its output is `augmentation.json`, not a shared-simulator bank. Do not mix those strategies in one directory.
