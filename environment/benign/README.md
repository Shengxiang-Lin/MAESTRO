# Benign Evidence Intervention

Consume only the canonical accepted Scene bank, reviewed reports, episodes and turns. Truncate a canonical trajectory at a returned batch, modify a single optional cited event claim, replay the prefix, require an identical legal next-decision reward contract, review the exact report and next Main action, and reconstruct Thinking. Stage 4 independently uses the unchanged canonical inputs.

```bash
python -m environment generate-benign --canonical-dir "$ROOT/trusted" --output-dir "$ROOT/benign" --target 250
```

The default configuration uses 16 workers. The target bounds review attempts, not accepted positives. The private augmentation.json reports available candidates, acceptance/rejections and reviewed decision records with original reference identity and input hashes. Scope is currently compact event facts and optional support removal at delegation positions. Unified deterministically replays every accepted candidate against the canonical inputs, checks exact prompt/action, reward and Thinking, then includes it in the common decision and private label bank. SFT and GRPO consume admitted examples. The acceptance gate reports capacity and review shortfall; a target of 250 attempts does not guarantee 250 positives. No real source access or independent corroboration is invented.
