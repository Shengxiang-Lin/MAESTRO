"""Validate public trajectory quotations before computing process scores."""
from __future__ import annotations
import re
from .quantities import quantity, contains_quantity, decimal_text, GROUPS, infer_currency_observation
from .references import normalized, contains_text_value
REPORT = re.compile('^reports\\[\\d+\\]\\.(?:finish_result\\.(?:result|summary)|trace_summary)$')

def evidence_fields(turn):
    fields = {}

    def walk(value, path):
        if isinstance(value, str):
            fields[path] = value
        elif isinstance(value, dict):
            for key, child in value.items():
                walk(child, f'{path}.{key}' if path else key)
        elif isinstance(value, list):
            for i, child in enumerate(value):
                walk(child, f'{path}[{i}]')
    walk(turn, '')
    return fields

def support_suggestions(value, unit, numeric, history):
    terms=set(re.findall(r"\w+", normalized(value)))
    candidates=[]
    for turn in history:
        for path,text in evidence_fields(turn).items():
            if not REPORT.fullmatch(path):continue
            try:
                exact=contains_quantity(text,value,unit) if numeric else contains_text_value(value,text)
            except ValueError:exact=False
            overlap=len(terms & set(re.findall(r"\w+",normalized(text)))) / max(len(terms),1)
            if exact or (not numeric and len(terms)>=2 and overlap>=0.6):
                candidates.append((int(exact),turn['turn'],f"T{turn['turn']}:{path}"))
    return [x[2] for x in sorted(candidates,reverse=True)[:4]]

def validate_scores(obj, goals, history):
    rows = obj.get('subgoal_results')
    by_id = {g['id']: g for g in goals}
    turns = {t['turn']: t for t in history}
    if not isinstance(rows, list) or len(rows) != len(by_id):
        raise ValueError('Expected exactly one result per subgoal')
    seen = set()
    results = []

    def citations(row, key):
        entries = row.get(key, [])
        if not isinstance(entries, list):
            raise ValueError(f'{key} must be a list')
        checked = []
        for ev in entries:
            citation_id = ev if isinstance(ev, str) else None
            if citation_id is not None:
                match = re.fullmatch(r'T([0-9]+):(.+)', citation_id)
                if match is None or int(match[1]) not in turns:
                    raise ValueError(f'Unknown evidence ID: {citation_id}')
                tid, path = int(match[1]), match[2]
                actual = evidence_fields(turns[tid]).get(path)
                if actual is None:
                    raise ValueError(f'Unknown evidence ID: {citation_id}')
                ev = {'turn': tid, 'field': path, 'quote': actual}
            if not isinstance(ev, dict):
                raise ValueError(f'Invalid {key} entry')
            turn, field, quote = (ev.get('turn'), ev.get('field'), ev.get('quote'))
            if type(turn) is not int or turn not in turns:
                raise ValueError(f'Invalid {key} turn: {turn}')
            if not isinstance(field, str) or not isinstance(quote, str) or (not quote.strip()):
                raise ValueError(f'Invalid {key} field/quote')
            if key == 'supporting_evidence' and (not REPORT.fullmatch(field)):
                raise ValueError('Supporting evidence must quote a report, not a request or guess')
            if key == 'confirmation_evidence' and field not in ('reasoning', 'answer'):
                raise ValueError('Confirmation must quote Main reasoning/answer, not a subagent report or request')
            if key == 'conflicting_evidence' and (not (REPORT.fullmatch(field) or field in ('reasoning', 'answer'))):
                raise ValueError('Invalid conflict evidence field')
            fields = evidence_fields(turns[turn])
            text = fields.get(field)
            if text is None or normalized(quote) not in normalized(text):
                eligible = [path for path, actual in fields.items() if normalized(quote) in normalized(actual) and (REPORT.fullmatch(path) if key == 'supporting_evidence' else path in ('reasoning', 'answer') if key == 'confirmation_evidence' else REPORT.fullmatch(path) or path in ('reasoning', 'answer'))]
                if len(eligible) == 1:
                    field = eligible[0]
                    text = fields[field]
            if text is None or normalized(quote) not in normalized(text):
                raise ValueError(f'{key} quote {quote!r} is not present in turn {turn} field {field}. Actual field: {str(text)[:3000]}. Copy an actual excerpt or mark the judgment 0.')
            verified = {'turn': turn, 'field': field, 'quote': quote, 'quote_match': 'literal' if quote in text else 'normalized'}
            if ev.get('reported_field', ev['field']) != field:
                verified['reported_field'] = ev.get('reported_field', ev['field'])
            if citation_id is not None:
                verified['evidence_id'] = citation_id
            checked.append(verified)
        return checked

    def position(ev):
        return 2 * ev['turn'] + (0 if ev['field'] == 'reasoning' else 1)
    for row in rows:
        key = row.get('id')
        if key not in by_id or key in seen:
            raise ValueError('Invalid/duplicate subgoal ID')
        seen.add(key)
        goal = by_id[key]
        for name in ('correctness', 'grounding', 'confirmation'):
            if type(row.get(name)) is not int or row[name] not in (0, 1):
                raise ValueError(f'Invalid binary judgment: {name}')
        value, unit = (row.get('observed_value'), row.get('observed_unit'))
        if goal['value_type'] in ('number', 'count', 'year') and 'reported_observed_unit' in row:
            value = row.get('reported_observed_value', value)
            unit = row['reported_observed_unit']
        if type(value) in (int, float):
            value = str(value)
        if unit is None:
            unit = ''
        if value is not None and (not isinstance(value, str)) or not isinstance(unit, str):
            raise ValueError('Invalid observed value/unit')
        if not isinstance(row.get('reason'), str) or not row['reason'].strip():
            raise ValueError('Missing justification')
        if row['correctness'] and (value is None or not value.strip()):
            raise ValueError('Correctness requires an actual observed value')
        support = citations(row, 'supporting_evidence')
        confirmation = citations(row, 'confirmation_evidence')
        conflict = citations(row, 'conflicting_evidence')
        if row['grounding'] and (not support):
            raise ValueError('Grounding requires literal report citations')
        if row['confirmation'] and (not confirmation):
            raise ValueError('Confirmation requires literal Main acceptance citations')
        numeric = goal['value_type'] in ('number', 'count', 'year')
        reported_value, reported_unit = value, unit
        if numeric and value is not None:
            value, unit = infer_currency_observation(value, unit, goal['unit'], [ev['quote'] for ev in support])
        if row['grounding'] and value is not None:
            if numeric:
                supported = any((contains_quantity(ev['quote'], value, unit) for ev in support))
            else:
                supported = any((contains_text_value(value, ev['quote'], goal['value_type']) for ev in support))
            if not supported:
                suggestions = support_suggestions(value, unit, numeric, history)
                raise ValueError(f"Candidate report IDs for this OBSERVED value (hints only; copy an actual span and revalidate): {suggestions}. Observed value {value!r} unit {unit!r} is absent from cited report quotes {[ev['quote'] for ev in support]}; extract the actual value or mark grounding=0. Do not substitute a reference value.")
        result = dict(row)
        result['observed_value'] = value
        result['observed_unit'] = unit
        notes = []
        for name, entries in (('supporting', support), ('confirmation', confirmation), ('conflicting', conflict)):
            result[name + '_evidence'] = entries
            result[name + '_turns'] = sorted({ev['turn'] for ev in entries})
        if row['confirmation'] and support and (max(map(position, confirmation)) <= min(map(position, support))):
            result['confirmation'] = 0
            notes.append('Main decision precedes supporting report (including within-turn ordering)')
        if row['confirmation'] and conflict and (max(map(position, confirmation)) <= max(map(position, conflict))):
            result['confirmation'] = 0
            notes.append('No Main confirmation after last cited conflict')
        if numeric and value is not None:
            try:
                observed = quantity(value, unit)
                expected = quantity(goal['expected_value'], goal['unit'])
                if goal['value_type'] == 'year' and observed[1] in ('', 'year') and expected[1] in ('', 'year'):
                    observed = (observed[0], 'year')
                    expected = (expected[0], 'year')
                if goal['value_type'] == 'count' and not expected[1] and observed[1] not in {g[0] for g in GROUPS if g[0]}:
                    observed = (observed[0], '')
                result['reported_observed_value'] = reported_value
                result['reported_observed_unit'] = reported_unit
                result['observed_value'] = decimal_text(observed[0])
                result['observed_unit'] = observed[1]
                if observed != expected:
                    result['correctness'] = 0
                    notes.append('Observed numeric quantity differs from reference')
            except ValueError:
                result['correctness'] = 0
                notes.append('Observed value is not an unambiguous numeric quantity')
        result['score'] = result['correctness'] * result['grounding'] * result['confirmation']
        result['status'] = 'achieved' if result['score'] else 'missing' if value is None else 'unresolved_conflict' if conflict and (not result['confirmation']) else 'incorrect' if not result['correctness'] else 'unsupported' if not result['grounding'] else 'not_used'
        if notes:
            result['validation_note'] = '; '.join(notes)
        results.append(result)
    return sorted(results, key=lambda row: int(row['id'][1:]))


def numbered_history(history, compact_metadata=False):
    """Attach stable citation IDs to eligible public fields without duplicating text."""
    seen_metadata = {}
    def walk(value, path, turn):
        if isinstance(value, str) and (REPORT.fullmatch(path) or path in ('reasoning', 'answer')):
            return {'evidence_id': f'T{turn}:{path}', 'text': value}
        if compact_metadata and isinstance(value, str) and len(value) > 128:
            if value in seen_metadata:
                return {'duplicate_of': seen_metadata[value]}
            seen_metadata[value] = f'T{turn}:{path}'
        if isinstance(value, dict):
            return {k: walk(v, f'{path}.{k}' if path else k, turn) for k, v in value.items()}
        if isinstance(value, list):
            return [walk(v, f'{path}[{i}]', turn) for i, v in enumerate(value)]
        return value
    return [walk(turn, '', turn['turn']) for turn in history]
