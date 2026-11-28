# MAESTRO Orchestration Design

MAESTRO uses the same orchestration idea in two forms.

## API Main: explicit scaffold

For closed/API models we cannot add trainable hidden-state heads. The Main therefore writes a compact explicit state in one API call:

1. revise evidence-grounded beliefs;
2. identify load-bearing dependencies;
3. choose an internal orchestration mode;
4. perform a qualitative consequence check;
5. emit the normal Orchestra runtime action.

The internal modes are:

- `advance`
- `verify`
- `retry`
- `reformulate`
- `switch`
- `rollback`
- `complete`

They are **not** new environment actions. The runtime still executes only `delegate_task` or `complete`.

The consequence check should be qualitative rather than fake calibrated probabilities: what useful state change is expected, what can fail if the bottleneck is ignored, and what cost is being spent.

This lets the API experiment test whether the orchestration decomposition itself helps a strong model, without changing model parameters.

## Trainable small Main: counterfactual evidence reasoning

The selected small Main uses the same configured LoRA projections in both stages.
Stage 1 (CER) supervises partial native Thinking on the original O1 prompt
with grounded implications. Matched Clean and Untrusted histories are paired;
contrastive ranking is enabled only for verified incompatible directions.
No special orchestration token, auxiliary state head, or oracle facts
are added. The original frozen LM head scores only answer tokens.

Stage 2 initializes LoRA from CER and optimizes the original Orchestra-o1
JSON actions using Global Recovery-aware GRPO on reviewed Untrusted
decisions. The Judge uses private evaluation context; the policy never
receives it. This is a one-step reward, not executed trajectory return.

Both stages share a Scene-level split. Pure GRPO, prediction-only CER
and historical Stage1 adapters provide controls. See train_maestro/README.md.

## Main hypotheses

1. Explicit orchestration structure should improve API models over the same model under the O1 prompt.
2. The same structure can be internalized by a smaller trainable Main.
3. Recovery should improve without collapsing into verify/retry everywhere.
4. Gains should persist under matched delegation/tool/token budgets.

Recommended metrics include final task success, recovery rate, premature completion rate, redundant retry rate, average delegations, token cost, and success per unit cost.
