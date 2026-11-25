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
            nn.GELU(),nn.Linear(head_size,3))

    def forward(self, hidden, attention, spans, edges):
        # Older claim tokens cannot see later feedback; final token can.
        end = int(attention.sum())-1
        g = F.layer_norm(hidden[end].float(),(hidden.shape[-1],))
        if not spans:
            return hidden.new_empty((0,4)), hidden.new_empty((0,3))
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
            relations = z.new_empty((0,3))
        return states,relations


def active_logits(logits, state_weight=None):
    """Unsupported classes have no gradient, even as implicit negatives."""
    if state_weight is None:
        return logits
    return logits.masked_fill(state_weight<=0, -1e4)


def claim_focus(row):
    """Pair-local priorities; never alter inputs or state labels."""
    focus = [{i for i,c in enumerate(h["claims"]) if c["state"] != 0}
             for h in row["histories"]]
    for selected,h in zip(focus,row["histories"]):
        for e in h["relations"]:
            if any(v==1 for v in e["labels"]):
                selected.update((e["a"],e["b"]))
    for m in row["matches"]:
        if m["changed"]:
            focus[0].add(m["clean"]); focus[1].add(m["faulty"])
    for change in row.get("slot_changes", []):
        if change["kind"] in ("modified","missing","added"):
            for side,key in enumerate(("clean","faulty")):
                if change[key] is not None:
                    focus[side].add(change[key])
    return focus


def evidence_loss(outputs, row, *, state_weight=None, semantic_weight=None,
                  relation_weight=0.5, cf_weight=0.3, cf_scales=None,
                  history_scale=1.0, background_weight=0.25):
    state_loss = outputs[0][0].new_zeros(())
    relation_loss = state_loss.clone()
    if not 0 < background_weight <= 1:
        raise ValueError("background_weight must be in (0, 1]")
    for (states,relations),history,w,focus in zip(outputs,row["histories"],row["weights"],claim_focus(row)):
        y = torch.tensor([c["state"] for c in history["claims"]],device=states.device,dtype=torch.long)
        logits = active_logits(states,state_weight)
        active = torch.ones_like(y,dtype=torch.bool) if state_weight is None else state_weight[y]>0
        if active.any():
            # Do not renormalize per history by the observed class weights:
            # that would cancel minority weighting in single-class histories.
            loss=F.cross_entropy(logits[active],y[active],reduction="none")
            if state_weight is not None:
                loss=loss*state_weight[y[active]]
            # Normalize relevance, not class weights, within each history.
            relevance = states.new_tensor([1. if i in focus else background_weight
                                           for i in range(len(y))])[active]
            state_loss = state_loss + w*(loss*relevance).sum()/relevance.sum()/history_scale
        if len(relations):
            labels = torch.tensor([e["labels"] for e in history["relations"]],
                                  device=states.device,dtype=relations.dtype)
            density = torch.tensor([e.get("semantic_weight",1.) for e in history["relations"]],
                                   device=states.device,dtype=relations.dtype)
            terms=[]
            semantic=labels[:,0]>=0
            if semantic.any():
                target=labels[semantic,:2]
                scores=relations[semantic,:2]
                weights=density[semantic]
                # A same-value relation is not a claim of provenance independence.
                losses=F.binary_cross_entropy_with_logits(scores,target,reduction="none").mean(-1)
                if semantic_weight is not None:
                    losses=losses*semantic_weight[target[:,1].long()]
                terms.append((losses*weights).sum()/weights.sum())
            dependency=labels[:,2]>=0
            if dependency.any():
                terms.append(F.binary_cross_entropy_with_logits(
                    relations[dependency,2],labels[dependency,2]))
            if terms:
                relation_loss = relation_loss + w*torch.stack(terms).mean()/history_scale
    inv_loss=state_loss.new_zeros(())
    rev_loss=state_loss.new_zeros(())
    inv,rev=[],[]
    if row["matches"]:
        a,b=[active_logits(o[0],state_weight) for o in outputs]
        for m in row["matches"]:
            i,j=m["clean"],m["faulty"]
            x=row["histories"][0]["claims"][i]["state"]
            y=row["histories"][1]["claims"][j]["state"]
            if state_weight is not None and (state_weight[x]<=0 or state_weight[y]<=0):
                continue
            if m["changed"]:
                rev.append(-0.5*(a[i].log_softmax(-1)[x]+b[j].log_softmax(-1)[y]))
            else:
                lp,lq=a[i].log_softmax(-1),b[j].log_softmax(-1)
                lm=torch.logaddexp(lp,lq)-0.6931471805599453
                inv.append(0.5*((lp.exp()*(lp-lm)).sum()+(lq.exp()*(lq-lm)).sum()))
    if inv:
        inv_loss=torch.stack(inv).mean()
    if rev:
        rev_loss=torch.stack(rev).mean()
    # Normalize within type AND compensate for rare revision-bearing rows
    # across the entire training split, not just within a particular pair.
    if cf_scales is None:
        cf_loss=(inv_loss+rev_loss)/max(1,int(bool(inv))+int(bool(rev)))
    else:
        cf_loss=cf_scales[0]*inv_loss+cf_scales[1]*rev_loss
    return {"loss":state_loss+relation_weight*relation_loss+cf_weight*cf_loss,
            "state_loss":state_loss,"relation_loss":relation_loss,"cf_loss":cf_loss,
            "cf_invariance_loss":inv_loss,"cf_revision_loss":rev_loss}
