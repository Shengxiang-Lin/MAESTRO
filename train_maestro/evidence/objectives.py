"""Native LM likelihood and counterfactual ranking on Thinking tokens."""
from __future__ import annotations
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def candidate_keys(rank):
    return ("supported", "counterfactual") if rank else ("supported",)


def row_objective(scores, rank, *, cf_weight=0.3, temperature=1.0):
    if set(scores) != set(candidate_keys(rank)):
        raise ValueError("unexpected CER candidate scores")
    positive = scores["supported"]
    prediction = -positive
    if rank:
        margins = (positive - scores["counterfactual"]).reshape(1)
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


def sequence_span_scores(backbone, lm_head, ids, spans, *, attention_context):
    """Only answer positions pass through the *original* frozen LM head.

    A causal token at prefix_length-1 predicts the first answer token.
    Chunked checkpointing avoids retaining full-vocabulary prompt logits.
    """
    with attention_context():
        hidden = backbone(input_ids=ids[None, :], use_cache=False,
                          return_dict=True).last_hidden_state[0]
    def logsum(states, labels):
        logits = lm_head(states)
        return -F.cross_entropy(logits.float(), labels, reduction="sum")
    scores = []
    for start, end in spans:
        if not 0 < start <= end <= len(ids):
            raise ValueError("invalid answer token span")
        if start == end:
            scores.append(hidden.new_zeros((), dtype=torch.float32))
            continue
        targets = ids[start:end]
        selected = hidden[start-1:end-1]
        terms = [checkpoint(logsum, h, y, use_reentrant=False)
                 if torch.is_grad_enabled() else logsum(h, y)
                 for h, y in zip(selected.split(64), targets.split(64))]
        scores.append(torch.stack(terms).sum() / len(targets))
    return torch.stack(scores)
