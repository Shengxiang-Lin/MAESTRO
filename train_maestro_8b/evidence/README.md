# Stage 1 — Paired counterfactual evidence and orchestration

Export schema `maestro.counterfactual_evidence_reasoning.v5` keeps the original
same-Scene, same-round Clean–Untrusted pairs. Each row has both histories,
grounded implications and verbatim reviewed O1 actions, with independent
ranking eligibility. Only the current side is an input; the other implication
is a rejected target only where publicly incompatible. Reverse ranking is
restricted to explicit different semantic values, delivered projections or
explicit support-claim contrast; unproven reverse comparisons are prediction
only. No private truth or future observations enter the prompts.

Train uses a deterministic shuffled partition of pairs: one side per pair per
epoch, swapped in the next epoch. Evidence prediction, eligible CF ranking
and the matching side's original action share the same LoRA, with unchanged
objective and default weights. For the separate clean terminal supervision,
20% of action slots are replaced by reviewed Clean Completion targets from
the same training Scene split. They are NOT paired counterfactuals. Replacement
positions are disjoint across a two-epoch cycle; terminal records are rotated
without replacement within an epoch. No extra forward is added. Each pair
sees both evidence sides over two complete epochs and at least one matched
action (not necessarily both). Actual direction-specific rank counts are
audited; a weaker reverse mask can reduce sequence scores. Repeated clean
decision IDs across distinct original fault pairs are intentional pair weights.

`action_train.jsonl` contains the full reviewed clean terminal pool only;
`action_val.jsonl` and `action_test.jsonl` retain all reviewed held-out actions.
Validation scores both evidence directions and all held-out actions separately
with side/category breakdown. Free-generation evaluation remains
`python -m train_maestro_8b.evidence.evaluate_actions --help`.
No forced completion or hidden-thought labels are introduced.

Re-export in a fresh run root with the old Scene split; train from the base,
not a recovery-only adapter. Training length violations or insufficient
terminal targets fail explicitly. Stage2 supports v5/v4/v3/v2 adapters; its
Untrusted-only data/reward design is unchanged.
