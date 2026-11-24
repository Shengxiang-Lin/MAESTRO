"""Lightweight contextual Claim state, relation, and paired revision learning."""
from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F


class EvidenceHead(nn.Module):
    def __init__(self, hidden_size, head_size=256):
        super().__init__()
        self.project = nn.Sequential(nn.LayerNorm(3*hidden_size),
            nn.Linear(3*hidden_size,head_size), nn.GELU())
        self.state = nn.Linear(head_size,4)
        self.relation = nn.Sequential(nn.Linear(4*head_size,head_size),
            nn.GELU(),nn.Linear(head_size,4))

    def forward(self, hidden, attention, spans, edges):
        # Older claim tokens cannot see later feedback; final token can.
        end = int(attention.sum())-1
        g = F.layer_norm(hidden[end].float(),(hidden.shape[-1],))
        local = torch.stack([hidden[a:b].float().mean(0) for a,b in spans])
        local = F.layer_norm(local,(hidden.shape[-1],))
        g = g.expand_as(local)
        z = self.project(torch.cat((local,g,local*g),dim=-1))
        states = self.state(z)
        if edges:
            a,b = zip(*[(e["a"],e["b"]) for e in edges])
            x,y = z[list(a)],z[list(b)]
            relations = self.relation(torch.cat((x,y,x*y,(x-y).abs()),dim=-1))
        else:
            relations = z.new_empty((0,4))
        return states,relations


def evidence_loss(outputs, row, *, state_weight=None, relation_weight=0.5,
                  cf_weight=0.3):
    state_loss = outputs[0][0].new_zeros(())
    relation_loss = state_loss.clone()
    total_weight = sum(row["weights"])
    for (states,relations),history,w in zip(outputs,row["histories"],row["weights"]):
        y = torch.tensor([c["state"] for c in history["claims"]],device=states.device)
        state_loss = state_loss + w*F.cross_entropy(states,y,weight=state_weight)/total_weight
        if len(relations):
            labels = torch.tensor([e["labels"] for e in history["relations"]],
                                  device=states.device,dtype=relations.dtype)
            active = labels >= 0
            if active.any():
                relation_loss = relation_loss + w*F.binary_cross_entropy_with_logits(
                    relations[active],labels[active])/total_weight
    cf_loss = state_loss.new_zeros(())
    if row["matches"]:
        a,b = outputs[0][0],outputs[1][0]
        terms = []
        for m in row["matches"]:
            i,j = m["clean"],m["faulty"]
            if m["changed"]:
                x = row["histories"][0]["claims"][i]["state"]
                y = row["histories"][1]["claims"][j]["state"]
                terms.append(-0.5*(a[i].log_softmax(-1)[x]+b[j].log_softmax(-1)[y]))
            else:
                p,q = a[i].softmax(-1),b[j].softmax(-1)
                mid = ((p+q)/2).clamp_min(1e-8)
                terms.append(0.5*(F.kl_div(mid.log(),p,reduction="sum")+
                                  F.kl_div(mid.log(),q,reduction="sum")))
        cf_loss = torch.stack(terms).mean()
    return {"loss":state_loss+relation_weight*relation_loss+cf_weight*cf_loss,
            "state_loss":state_loss,"relation_loss":relation_loss,"cf_loss":cf_loss}
