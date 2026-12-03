"""Check explicit output claims extracted without showing the verified answer."""
import math
import re

MAX_CLAIM_UNITS = 12

EXTRACT_SYSTEM = '''Extract explicit claims about FINAL requested output values from the supplied reasoning.
Do not calculate, correct, judge or rewrite anything. You are given field names and types, but no expected values.
For a single scalar answer, assign explicit final-count, final-date, winner or final-answer claims to field "answer".
Do not extract intermediate input values, thresholds, total retrieved rows, or disputed alternatives as final outputs.
If reasoning gives an incorrect final value, still extract exactly that incorrect value.
Return ONLY {"claims":[{"field":"one supplied output field","value":<typed JSON scalar>,"quote":"exact substring of the reasoning asserting that value"}],"adjudications":[]}.
Extract every explicit final-output claim. If no final value is explicitly asserted, claims is [].
Also return "adjudications":[] unless the reasoning declares a contested reported value true/false, correct/incorrect, verified, or resolved.
Use the supplied unresolved alternatives to identify such assertions about the DISPUTED record, not independent facts about the requested target.
For each adjudication return {"field":"disputed field","quote":"exact substring asserting which reported value is right or wrong"}.
An unchanged computed outcome does not settle which input report is true. Merely stating that alternatives yield the same answer is not an adjudication.
'''


def output_values(contract):
    row = contract['derived_outputs'][0]
    return row['answer'] if isinstance(row.get('answer'), dict) else row


def extraction_request(reasoning, contract):
    values = output_values(contract)
    return {'reasoning_to_extract': reasoning,
            'output_field_types': {field: type(value).__name__ for field, value in values.items()},
            **({'unresolved_alternatives': contract['unresolved_reported_alternatives']}
               if contract.get('unresolved_reported_alternatives') else {})}


def claim_issues(extracted, reasoning, contract):
    if (not isinstance(extracted, dict) or not {'claims'} <= set(extracted) <= {'claims', 'adjudications'}
            or not isinstance(extracted['claims'], list)
            or not isinstance(extracted.get('adjudications', []), list)):
        return ['invalid_output_claim_extraction']
    expected = output_values(contract); issues = []
    disputes = {binding['field'] for binding in contract.get('unresolved_reported_alternatives', [])}
    if disputes and not isinstance(extracted.get('adjudications'), list):
        return ['missing_dispute_adjudication_extraction']
    for adjudication in extracted.get('adjudications', []):
        if (not isinstance(adjudication, dict) or set(adjudication) != {'field', 'quote'}
                or adjudication['field'] not in disputes or not adjudication['quote']
                or adjudication['quote'] not in reasoning):
            return ['dispute_adjudication_not_textually_bound']
        issues.append('disputed_value_adjudicated_without_public_proof:' + adjudication['field'])
    for claim in extracted['claims']:
        if not isinstance(claim, dict) or set(claim) != {'field', 'value', 'quote'}:
            return ['invalid_output_claim_extraction']
        field, value, quote = claim['field'], claim['value'], claim['quote']
        if field not in expected or not isinstance(quote, str) or not quote or quote not in reasoning:
            return ['output_claim_not_textually_bound']
        if type(value) in (int, float):
            tokens = re.findall(r'(?<![\w.])-?\d+(?:\.\d+)?(?![\w.])', quote)
            anchored = math.isfinite(value) and (any(float(t) == value for t in tokens) or value in cardinal_values(quote))
        elif isinstance(value, str):
            anchored = value in quote
        else: anchored = False
        if not anchored: return ['output_claim_value_not_in_quote']
        actual = expected[field]
        numeric = type(value) in (int, float) and type(actual) in (int, float)
        if not (numeric and value == actual or type(value) is type(actual) and value == actual):
            issues.append('reasoning_output_disagrees_with_public_derivation:' + field)
    return issues


def reasoning_units(text, *, evidence_quotes=()):
    """Keep contradictory conclusions in separate, answer-blind extraction calls."""
    spans = []
    for marker in re.finditer(r'(?:Evidence|The returned findings? state)\s*:\s*', text, re.I):
        cursor = marker.end()
        while cursor < len(text):
            separator = re.match(r"[\s;,\"']*(?:and\s+)?", text[cursor:])
            cursor += separator.end()
            quote = next((q for q in evidence_quotes if q and text.startswith(q, cursor)), None)
            if quote is None: break
            spans.append((cursor, cursor + len(quote))); cursor += len(quote)
    for start, end in sorted(set(spans), reverse=True):
        text = text[:start] + '[quoted public result]' + text[end:]
    return [unit for unit in re.split(r'(?<=[.!?;])\s+', text.strip()) if unit]


_CARDINAL = dict(zip(('zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen').split(), range(20)))
_CARDINAL.update(dict(zip(('twenty thirty forty fifty sixty seventy eighty ninety').split(), range(20, 100, 10))))


def cardinal_values(text):
    """Literal English number words are anchors, never a fresh calculation."""
    units = '|'.join(word for word, value in _CARDINAL.items() if 1 <= value <= 9)
    teens = '|'.join(word for word, value in _CARDINAL.items() if value < 20)
    tens = '|'.join(word for word, value in _CARDINAL.items() if value >= 20)
    small = '(?:' + tens + ')(?:[ -]+(?:' + units + '))?|(?:' + teens + ')'
    base = '(?:(?:' + units + ')[ -]+hundred(?:[ -]+(?:and[ -]+)?(?:' + small + '))?|(?:' + small + '))'
    pattern = r'\b' + base + '(?:[ -]+thousand(?:[ -]+(?:and[ -]+)?' + base + ')?)?' + r'\b'
    values = []
    for phrase in re.findall(pattern, text.casefold()):
        total = current = 0; seen = False
        for word in re.split('[ -]+', phrase):
            if word in _CARDINAL: current += _CARDINAL[word]; seen = True
            elif word == 'hundred': current = max(current, 1) * 100; seen = True
            elif word == 'thousand': total += max(current, 1) * 1000; current = 0; seen = True
        if seen: values.append(total + current)
    return values
