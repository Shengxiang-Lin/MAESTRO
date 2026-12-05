"""Current-round prose contracts compiled without source contents or future results."""
from __future__ import annotations

import json
import re

LOCAL_TASK_CONTRACT_VERSION = 'maestro.local_task_contract.v1'


def compile_task_contract(target: dict, catalog: dict) -> dict:
    """Project local operators into public task obligations, never executable IDs.

    Private source rows, gold answers and future tasks are deliberately not inputs.
    Unsupported operators fail closed rather than producing incomplete instructions.
    """
    local_steps = {s["id"]: i for i, s in enumerate(target["operator_chain"], 1)}
    external_steps = {n: "earlier_returned_group_" + str(i)
                      for i, n in enumerate(target.get("external_inputs", []), 1)}
    scopes = {}
    schemas = {}
    for i, node in enumerate(target.get('external_inputs', [])):
        fields = target.get('input_schema', {}).get(f'input_{i}', [])
        group = ('group ' + str(i + 1) + ' of ' if
                 'required_tools' in target and len(external_steps) > 1 else '')
        scopes[node] = ('earlier returned ' + group
                        + (', '.join(fields) or 'evidence') + ' records')
        schemas[node] = fields
    clauses, steps, filters = [], [], []
    supported = True
    source_names = {sid: f"{sid} ({catalog[sid]['title']})"
                    + (" at " + catalog[sid]["resource_url"] if catalog[sid].get("resource_url") else "")
                    for sid in target["source_ids"]}
    for number, original in enumerate(target['operator_chain'], 1):
        op = original['op']
        inputs = original.get('inputs', [])
        origins = [scopes.get(n, 'earlier returned records') for n in inputs]
        origin = origins[0] if origins else 'the available records'
        fields = schemas.get(inputs[0], []) if inputs else []
        step = {'step': number, 'operation': op, 'input_scopes': origins,
                'input_steps': [local_steps[n] if n in local_steps else external_steps[n] for n in inputs]}
        # Exclude original program IDs and executable links from the projection.
        step.update({k: v for k, v in original.items()
                     if k not in {'id', 'op', 'inputs', 'evidence_acquisition', 'computation_execution'}})
        sid = original.get('source_id')
        text = ''
        scope = origin
        if op == 'scan':
            scope = sid + ' records'
            text = f'Read {sid} and collect its available records.'
        elif op == 'lookup_by_key':
            key, source_key = original['input_key_field'], original['source_key_field']
            text = f'Use {key} from {origin} to query {sid} by {source_key}.'
            scope = sid + ' records'
        elif op in {'filter_eq', 'filter_gte'}:
            comparison = 'equal to' if op == 'filter_eq' else 'at least'
            value = json.dumps(original['value'], ensure_ascii=False)
            text = f'In {origin}, keep only records with {original["field"]} {comparison} {value}.'
            filters.append({'step': number, 'scope': origin, 'field': original['field'],
                            'comparison': comparison, 'value': original['value']})
        elif op == 'project':
            fields = list(original['fields'])
            rename = original.get('rename_fields', {})
            text = 'Retain ' + ', '.join(fields) + '.'
            if rename:
                text += ' Name ' + ', '.join(f'{k} as {v}' for k, v in rename.items()) + '.'
            fields = [rename.get(f, f) for f in fields]
        elif op == 'join':
            left, right = original['left_on'], original['right_on']
            text = f'Match {origins[0]} with {origins[1]} using {left} = {right}.'
            scope = ('records matched in step ' + str(number)
                     if 'required_tools' in target else 'the matched records')
            fields = list(dict.fromkeys(f for n in inputs for f in schemas.get(n, [])))
        elif op == 'unique':
            text = 'Remove duplicate records from this selection.'
        elif op == 'group_count':
            text = f'Count the selected records separately for each {original["field"]}.'
            fields = [original['field'], 'count']
        elif op == 'goal_compute':
            goal = original['goal_operation']
            args = ', '.join(original['input_fields'])
            operation = goal['op']
            meanings = {
                'temporal_difference': 'calculate the elapsed days between',
                'temporal_midpoint': 'calculate the midpoint date between',
                'geographic_distance': 'calculate the great-circle distance in kilometres between',
                'compare_select': f'select the {goal.get("direction", "higher")} value from',
                'verify': f'explain the {goal.get("relation", "comparison")} judgment using',
                'arithmetic': f'calculate {goal.get("function", "the specified arithmetic").replace("_", " ")} of',
            }
            if operation not in meanings:
                supported = False
            text = f'Using {origin}, {meanings.get(operation, operation)} {args}; store it as {original["output_field"]}.'
            if operation == 'geographic_distance':
                text += ' Round to the nearest kilometre.'
            if 'round_digits' in goal:
                text += f' Round to {goal["round_digits"]} decimal places.'
            fields = list(fields) + [original['output_field']]
        elif op == 'goal_format':
            text = 'Format the answer with ' + ', '.join(
                f'{key} from {value}' for key, value in original['bindings'].items()) + '.'
            if original['output_kind'] == 'date_time':
                text += ' Use YYYY-MM-DD.'
            fields = [original['output_field']]
        else:
            supported = False
        acquisition = original.get("evidence_acquisition") or {}
        route = acquisition.get("strategy")
        if route == "search_then_extract":
            text += (f" Find the source page for {sid} with GoogleSearchAction, "
                     "then use ExtractUrlContentAction on the returned URL.")
        elif route == "direct_extract":
            text += f" Use ExtractUrlContentAction on the known URL for {sid}."
        elif route == "search_only":
            text += f" Use GoogleSearchAction to obtain the relevant snippets for {sid}."
        if original.get("computation_execution"):
            text += " Use ExecuteCodeAction on the already returned operands."
        step['instruction'] = text
        steps.append(step)
        scopes[original['id']] = scope
        schemas[original['id']] = fields
        # Preserve operation order, including intermediate projection and deduplication.
        if op != 'scan' or route:
            clauses.append((f"Step {number}: " if 'required_tools' in target else '') + text)
    output = list(target['outputs']['typed_relation'])
    intro = ('Inspect ' + '; '.join(source_names.values()) + '. ' if source_names
             else 'Use the previously returned evidence. ')
    if not clauses:
        clauses = ['Collect the available records and preserve their field associations.']
    instruction = intro + ' '.join(clauses) + ' Return only ' + ', '.join(output) + ' with supporting observations.'
    return {'version': LOCAL_TASK_CONTRACT_VERSION, 'steps': steps, 'filters': filters,
            'source_ids': list(target['source_ids']), 'output_fields': output,
            'reference_instruction': instruction, 'operator_supported': supported}


def contract_prose_issues(instruction: str, contract: dict) -> list[str]:
    """Necessary lexical checks, not a claim of unrestricted NL equivalence."""
    issues = []
    for condition in contract['filters']:
        field = re.escape(condition['field']).replace('_', r'[ _-]')
        value = str(condition['value'])
        if (not re.search(r'(?<!\w)' + field + r'(?!\w)', instruction, re.I)
                or value.casefold() not in instruction.casefold()):
            issues.append('condition_missing:' + str(condition['step']))
    return issues


def public_identifier_join(target: dict, delivered: dict) -> dict | None:
    """Witness finite public ID lists only when all groups join on case_id."""
    parents = target.get('depends_on', [])
    external = set(target.get('external_inputs', []))
    if len(parents) < 2 or len(external) != len(parents):
        return None
    origins = {node: {node} for node in external}
    complete_join = False
    for index, step in enumerate(target['operator_chain']):
        inputs = step.get('inputs', [])
        groups = [origins.get(node) for node in inputs]
        if (step['op'] == 'join'
                and step.get('left_on') == step.get('right_on') == 'case_id'
                and len(groups) == 2 and all(groups)):
            merged = set.union(*groups)
            origins[step.get('id', str(index))] = merged
            complete_join |= merged == external
        elif (step['op'] in {'unique', 'project'} and len(groups) == 1
              and groups[0] and (step['op'] == 'unique'
                                or step.get('fields') == ['case_id'])):
            origins[step.get('id', str(index))] = groups[0]
    if not complete_join:
        return None
    token = r'Dossier-[A-Za-z0-9]+'
    listing = token + r'(?:\s*(?:,\s*(?:and\s+)?|and\s+)' + token + r')*'
    pattern = re.compile(r'(?:(\d+|one|two|three|four|five|six|seven|eight|nine|ten) dossiers? match both clues:\s*)?(' + listing + r')[.;]*', re.I)
    numbers = {word: i for i, word in enumerate(['one','two','three','four','five','six','seven','eight','nine','ten'], 1)}
    groups = []
    for parent in parents:
        text = delivered[parent]['finish_result']['result'].strip()
        match = pattern.fullmatch(text)
        if match:
            ids = re.findall(token, match.group(2), re.I)
            count = match.group(1)
        else:
            try:
                records = json.loads(text)
            except (ValueError, TypeError):
                return None
            if (not isinstance(records, list) or not records or any(
                    not isinstance(r, dict) or set(r.get('values', {})) != {'case_id'}
                    or not isinstance(r['values']['case_id'], str)
                    or not re.fullmatch(token, r['values']['case_id'], re.I)
                    for r in records)):
                return None
            ids = [r['values']['case_id'] for r in records]
            count = None
        if (len(set(ids)) != len(ids) or (count and len(ids) !=
                (int(count) if count.isdigit() else numbers[count.casefold()]))):
            return None
        groups.append(ids)
    return {'input_identifier_sets': groups,
            'shared_identifiers': sorted(set.intersection(*(set(g) for g in groups))),
            'scope': 'Literal overlap of already returned public lists, not new source evidence or a future result.'}


def compile_prose_requirements(instruction, expected):
    """Fill omitted public obligations; never replace or erase authored claims."""
    contract = expected.get("semantic_contract") or {}
    sources = expected.get("public_source_descriptions", [])
    missing_sources = [sid for sid in expected["source_ids"]
                       if not re.search(r"(?<!\w)" + re.escape(sid) + r"(?!\w)",
                                        instruction, re.I)]
    if missing_sources:
        names = {x["source_id"]: x.get("title", x["source_id"]) for x in sources}
        instruction = instruction.rstrip(". ") + ". Inspect " + "; ".join(
            sid + " (" + names.get(sid, sid) + ")" for sid in missing_sources) + "."
    for condition in contract.get("filters", []):
        field = re.escape(condition["field"]).replace("_", r"[ _-]")
        # A mentioned but wrong condition is NOT an omission to repair.
        if not re.search(r"(?<!\w)" + field + r"(?!\w)", instruction, re.I):
            step = next(s for s in contract["steps"] if s["step"] == condition["step"])
            instruction = instruction.rstrip(". ") + ". " + step["instruction"]
    return instruction
