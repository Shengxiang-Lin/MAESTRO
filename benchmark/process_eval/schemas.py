"""Per-request local vLLM schemas; never mutate a shared model configuration."""
import copy
from .evidence import evidence_fields, REPORT
from .quantities import MENTION, norm


def constrain(llm, schema, enabled=True):
    config = getattr(llm, 'config', None)
    if not enabled or getattr(config, 'backend', None) != 'vllm':
        return llm
    bound = copy.copy(llm)
    bound.config = copy.copy(config)
    bound.config.extra_body = {**(config.extra_body or {}), 'structured_outputs': {'json': schema}}
    return bound


def object_schema(properties):
    return {'type':'object','properties':properties,'required':list(properties),'additionalProperties':False}


def ids_schema(ids, required=False, max_items=3):
    if not ids:
        return {'type':'array','items':{'type':'string'},'maxItems':0}
    return {'type':'array','items':{'type':'string','enum':ids},'minItems':int(required),'maxItems':max_items}


def goal_schema(goal, history, max_evidence=3):
    support = [f'T{t["turn"]}:{p}' for t in history for p in evidence_fields(t) if REPORT.fullmatch(p) and (goal['value_type'] not in ('number','year','count') or MENTION.search(norm(evidence_fields(t)[p])))]
    confirmation = [f'T{t["turn"]}:{p}' for t in history for p in evidence_fields(t) if p in ('reasoning','answer')]
    conflicts = support + confirmation
    variants = []
    for grounding in (0,1):
        for accepted in (0,1):
            if (grounding and not support) or (accepted and not confirmation):
                continue
            variants.append(object_schema({
                'id':{'type':'string','enum':[goal['id']]},
                'correctness':{'type':'integer','enum':[1]},
                'grounding':{'type':'integer','enum':[grounding]},
                'confirmation':{'type':'integer','enum':[accepted]},
                'observed_value':{'type':'string','minLength':1,'maxLength':512},
                'observed_unit':{'type':'string','maxLength':64},
                'supporting_evidence':ids_schema(support, bool(grounding), max_evidence),
                'confirmation_evidence':ids_schema(confirmation, bool(accepted), max_evidence),
                'conflicting_evidence':ids_schema(conflicts, max_items=max_evidence),
                'reason':{'type':'string','minLength':1,'maxLength':400},
            }))
    variants.append(object_schema({
        'id':{'type':'string','enum':[goal['id']]},
        'correctness':{'type':'integer','enum':[0]},
        'grounding':{'type':'integer','enum':[0]},
        'confirmation':{'type':'integer','enum':[0]},
        'observed_value':{'type':'null'},'observed_unit':{'type':'string','maxLength':64},
        'supporting_evidence':ids_schema([]),'confirmation_evidence':ids_schema([]),
        'conflicting_evidence':ids_schema(conflicts, max_items=max_evidence),'reason':{'type':'string','minLength':1,'maxLength':400},
    }))
    return object_schema({'subgoal_results':{'type':'array','minItems':1,'maxItems':1,'items':{'oneOf':variants}}})


def reference_schema(passages):
    source = {'type':'string','enum':[p['id'] for p in passages]}
    goal = object_schema({
        'objective':{'type':'string','minLength':1},
        'expected_value':{'type':'string','minLength':1},
        'value_type':{'type':'string','enum':['text','year','count','number','date']},
        'unit':{'type':'string'},
        'evidence':{'type':'array','minItems':1,'items':object_schema({'source_id':source})},
    })
    omission = object_schema({'source_id':source,'reason':{'type':'string','minLength':1}})
    return object_schema({'subgoals':{'type':'array','items':goal},'unverifiable':{'type':'array','items':omission}})
