"""Native LM likelihood and bidirectional counterfactual ranking."""
from __future__ import annotations
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def candidate_indices(n, rank):
    if n not in (1, 2) or rank and n != 2:
        raise ValueError("invalid CER row")
    return [(i, j) for i in range(n) for j in range(n) if rank or i == j]


def row_objective(scores, n, rank, *, cf_weight=0.3, temperature=1.0):
    positive = torch.stack([scores[i, i] for i in range(n)])
    prediction = -positive.mean()
    if rank:
        margins = positive - torch.stack([scores[i, 1-i] for i in range(2)])
        counterfactual = F.softplus(-margins / temperature).mean()
    else:
        margins = positive.new_empty(0)
        counterfactual = prediction.new_zeros(())
    return prediction + cf_weight * counterfactual, prediction, counterfactual, margins


def sequence_score(backbone, lm_head, ids, prefix_length, *, attention_context):
    """Only answer positions pass through the *original* frozen LM head.

    A causal token at prefix_length-1 predicts the first answer token.
    Chunked checkpointing avoids retaining full-vocabulary prompt logits.
    """
    with attention_context():
        hidden = backbone(input_ids=ids[None, :], use_cache=False,
                          return_dict=True).last_hidden_state[0]
    targets = ids[prefix_length:]
    selected = hidden[prefix_length-1:-1]
    if len(targets) == 0 or len(selected) != len(targets):
        raise ValueError("invalid answer token boundary")
    def logsum(states, labels):
        logits = lm_head(states)
        return -F.cross_entropy(logits.float(), labels, reduction="sum")
    terms = []
    for h, y in zip(selected.split(64), targets.split(64)):
        terms.append(checkpoint(logsum, h, y, use_reentrant=False)
                     if torch.is_grad_enabled() else logsum(h, y))
    return torch.stack(terms).sum() / len(targets)
