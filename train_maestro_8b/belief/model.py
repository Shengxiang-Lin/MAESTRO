"""One typed Evidence Head and two objectives: BCE plus paired margin contrast."""
from __future__ import annotations

from collections import defaultdict
import torch
from torch import nn
from torch.nn import functional as F
from .units import KINDS

MARGIN = 0.5


class EvidenceHead(nn.Module):
    def __init__(self, hidden_size, head_size=256):
        super().__init__()
        # First/last preserve ordered roles, mean supports arbitrary groups.
        # A fixed one-hot query type disambiguates agreement vs independence.
        self.project = nn.Sequential(
            nn.LayerNorm(5*hidden_size + len(KINDS)),
            nn.Linear(5*hidden_size + len(KINDS), head_size), nn.GELU(),
        )
        self.classifier = nn.Linear(head_size, 1)

    def forward(self, hidden, attention, spans, units):
        if len(spans) != len(units):
            raise ValueError("unit span count mismatch")
        if not spans:
            return hidden.new_empty((0,), dtype=torch.float32), hidden.new_empty((0, self.classifier.in_features), dtype=torch.float32)
        end = int(attention.sum())-1
        g = F.layer_norm(hidden[end].float(), (hidden.shape[-1],))
        # Reuse repeated report/claim spans within a history.
        pooled = {s: F.layer_norm(hidden[s[0]:s[1]].float().mean(0), (hidden.shape[-1],))
                  for s in {tuple(s) for group in spans for s in group}}
        vectors = []
        for group, unit in zip(spans, units):
            local = torch.stack([pooled[tuple(s)] for s in group])
            mean = local.mean(0)
            kind = F.one_hot(torch.tensor(unit["kind"], device=hidden.device), len(KINDS)).float()
            vectors.append(torch.cat((local[0], local[-1], mean, g, mean*g, kind)))
        z = F.normalize(self.project(torch.stack(vectors)).float(), dim=-1)
        return self.classifier(z).squeeze(-1).float(), z


def evidence_loss(outputs, row, *, label_weight=None, cf_scales=None,
                  history_scale=1., evidence_weight=1., cf_weight=.3):
    zero = outputs[0][0].new_zeros(())
    evidence = zero
    for (logits, _), history, weight in zip(outputs, row["histories"], row["weights"]):
        if not history["units"]:
            continue
        labels = torch.tensor([u["label"] for u in history["units"]], device=logits.device, dtype=logits.dtype)
        losses = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
        if label_weight is not None:
            losses = losses * label_weight[labels.long()]
        # Equal mass per present requirement family, rather than per clique edge.
        groups = defaultdict(list)
        for i, unit in enumerate(history["units"]):
            groups[unit["kind"]].append(i)
        evidence = evidence + weight * torch.stack([losses[ids].mean() for ids in groups.values()]).mean()/history_scale
    stable, changed = [], []
    for match in row["matches"]:
        a = outputs[0][1][match["clean"]]
        b = outputs[1][1][match["faulty"]]
        distance = (1 - F.cosine_similarity(a, b, dim=0)).clamp(0, 2)
        if match["changed"]:
            changed.append(F.relu(MARGIN - distance).square())
        else:
            stable.append(distance.square())
    inv = torch.stack(stable).mean() if stable else zero
    rev = torch.stack(changed).mean() if changed else zero
    if cf_scales is None:
        cf = (inv + rev)/max(1, int(bool(stable)) + int(bool(changed)))
    else:
        cf = cf_scales[0]*inv + cf_scales[1]*rev
    # Unpaired rows in contrast-only ablations have zero training signal;
    # retain a differentiable zero without training the BCE classifier.
    total = (evidence_weight*evidence if evidence_weight else zero) + (cf_weight*cf if cf_weight else zero)
    if not total.requires_grad:
        total = total + sum(z.sum()*0 for _,z in outputs)
    return {"loss": total,
            "evidence_loss": evidence, "contrastive_loss": cf,
            "stable_loss": inv, "changed_loss": rev}
