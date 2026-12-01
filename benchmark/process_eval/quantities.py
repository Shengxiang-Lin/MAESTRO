"""Exact scalar/unit normalization shared by references and trajectory evidence."""
from __future__ import annotations
import re
import unicodedata
from decimal import Decimal
NUMBER = '[+-]?(?:\\d{1,3}(?:,\\d{3})+|\\d+)(?:\\.\\d+)?'
SCALES = {'thousand': '1000',
 'million': '1000000',
 'billion': '1000000000',
 'trillion': '1000000000000',
 'quadrillion': '1000000000000000',
 'quintillion': '1000000000000000000',
 'lakh': '100000',
 'crore': '10000000'}
GROUPS = [('m', '1', ('m', 'meter', 'meters', 'metre', 'metres')),
 ('m', '1000', ('km', 'kilometer', 'kilometers', 'kilometre', 'kilometres')),
 ('m', '0.01', ('cm', 'centimeter', 'centimeters')),
 ('m', '0.001', ('mm','millimeter','millimeters','millimetre','millimetres')),
 ('m', '0.3048', ('ft', 'foot', 'feet')),
 ('m', '1609.344', ('mi', 'mile', 'miles')),
 ('g', '1', ('g', 'gram', 'grams')),
 ('g', '1000', ('kg', 'kilogram', 'kilograms')),
 ('g', '453.59237', ('lb', 'lbs', 'pound', 'pounds')),
 ('m2', '1', ('m2', 'm²', 'sq m', 'square meter', 'square meters')),
 ('m2', '1000000', ('km2', 'km²', 'sq km', 'square kilometer', 'square kilometers')),
 ('m2', '10000', ('ha', 'hectare', 'hectares')),
 ('year', '1', ('year', 'years', 'yr', 'yrs')),
 ('minute', '1', ('min', 'minute', 'minutes')),
 ('minute', '60', ('h', 'hour', 'hours')),
 ('g/100g', '1', ('g/100g', 'g per 100g', 'grams per 100g')),
 ('USD', '1', ('usd', 'dollar', 'dollars', '$', 'us$')),
 ('INR', '1', ('inr', 'rupee', 'rupees', '₹')),
 ('INR/USD', '1', ('inr/usd', '₹ per usd', 'inr per usd', 'per usd')),
 ('USD/lb', '1', ('usd/lb', '$/lb', 'usd per lb')),
 ('Wh', '1', ('wh', 'watt-hour', 'watt-hours')),
 ('m/s', '1000', ('km/s', 'kilometers per second', 'kilometres per second')),
 ('orbit', '1', ('orbit', 'orbits')),
 ('m/s', '1', ('m/s', 'meters per second', 'metres per second')),
 ('', '0.01', ('%', 'percent')),
 ('USD','0.01',('cent','cents','us cent','us cents','usd cents')),
 ('cup','1',('cup','cups')),
 ('g/cup','1',('g/cup','grams per cup','g per cup'))]

def norm(value):
    return ' '.join(unicodedata.normalize('NFKC', str(value)).casefold().split()).replace('−', '-')
ALIASES = {norm(alias): (unit, Decimal(factor)) for unit, factor, aliases in GROUPS for alias in aliases}

def decimal_text(value):
    return format(value, 'f')

def unit_info(unit):
    unit = norm(unit).strip().rstrip('.')
    factor = Decimal(1)
    for scale, multiplier in SCALES.items():
        if unit == scale or unit.startswith(scale + ' '):
            factor *= Decimal(multiplier)
            unit = unit[len(scale):].strip()
            break
    canonical, conversion = ALIASES.get(unit, (unit, Decimal(1)))
    return (canonical, factor * conversion)

def quantity(value, unit=''):
    """Parse one entire quantity, retaining unknown units; reject composite values."""
    value = norm(value).strip().rstrip('.')
    value = re.sub(r'^(?:approximately|about|approx\.?|[~≈])\s*', '', value)
    currency = ''
    for prefix, name in (('us$', 'USD'), ('$', 'USD'), ('₹', 'INR')):
        if value.startswith(prefix):
            currency = name
            value = value[len(prefix):].strip()
            break
    m = re.fullmatch('(' + NUMBER + ')\\s*([^=<>;:()]*?)', value)
    if not m:
        raise ValueError(f'Not a single numeric quantity: {value!r}')
    scalar = Decimal(m[1].replace(',', ''))
    suffix = m[2].strip()
    if re.search('\\d', suffix) and norm(suffix) not in ALIASES:
        raise ValueError(f'Ambiguous numeric quantity: {value!r}')
    scale = Decimal(1)
    for label, factor in SCALES.items():
        if suffix == label or suffix.startswith(label + ' '):
            scale = Decimal(factor)
            suffix = suffix[len(label):].strip()
            break
    if currency and suffix in ('k', 'm', 'b', 't'):
        scale *= Decimal({'k':'1000','m':'1000000','b':'1000000000','t':'1000000000000'}[suffix])
        suffix = ''
    if currency:
        if not suffix:
            suffix = currency
        elif suffix in ('/lb', 'per lb', 'per pound'):
            suffix = 'USD/lb' if currency == 'USD' else currency + '/lb'
        elif suffix in ('per usd', '/usd'):
            suffix = currency + '/USD'
        else:
            suffix = currency + ' ' + suffix
    embedded, embedded_factor = unit_info(suffix)
    declared, declared_factor = unit_info(unit)
    if suffix and unit and declared and (embedded != declared):
        raise ValueError(f'Contradictory embedded/declared units: {suffix!r}, {unit!r}')
    if suffix:
        if not declared and norm(unit) in SCALES and scale == 1:
            scale *= declared_factor
        return (scalar * scale * embedded_factor, embedded)
    return (scalar * scale * declared_factor, declared)
UNIT_PATTERN = '|'.join((re.escape(s) for s in sorted([*ALIASES, '/lb', '/usd', 'per lb', 'per pound'], key=len, reverse=True)))
MENTION = re.compile('(?<![\\w.,])(?:us\\$|\\$|₹)?' + NUMBER + '(?:\\s*(?:' + '|'.join(SCALES) + ')\\b)?' + '(?:\\s*(?:' + UNIT_PATTERN + ')(?![\\w/]))?', re.I)

def contains_quantity(text, value, unit=''):
    target = quantity(value, unit)
    text = re.sub(r'(?m)^\s*step\s+\d+\s*:\s*', '', norm(text))
    for m in MENTION.finditer(norm(text)):
        try:
            found = quantity(m[0])
            if found == target:
                return True
            if not found[1] and quantity(m[0], unit) == target:
                return True
        except ValueError:
            pass
    # A unit may precede a bare result: "convert to millimeters to get 68".
    # Infer only a single explicit compatible unit; never choose between scales.
    factors = {factor for alias, (base, factor) in ALIASES.items()
               if base == target[1] and re.search(r'(?<![\w/])' + re.escape(alias) + r'(?![\w/])', text)}
    if len(factors) == 1:
        factor = next(iter(factors))
        for mention in MENTION.finditer(text):
            found = quantity(mention[0])
            if not found[1] and found[0] * factor == target[0]:
                return True
    # Explicit one-unit equalities establish rates without guessing conversions.
    if '/' in target[1]:
        numerator, denominator = target[1].split('/', 1)
        aliases = [re.escape(alias) for alias, (base, factor) in ALIASES.items() if base == denominator and factor == 1]
        if aliases:
            pattern = r'(?<![\w.])1\s*(?:' + '|'.join(sorted(aliases, key=len, reverse=True)) + r')\s*=\s*'
            for equation in re.finditer(pattern, norm(text)):
                mention = MENTION.match(norm(text)[equation.end():])
                if mention:
                    observed = quantity(mention[0])
                    if observed == (target[0], numerator):
                        return True
    return False

def normalize_goal_value(expected, kind, unit):
    """Prevent simple quantities typed as text from bypassing numeric comparison."""
    if kind in {'number', 'count', 'year'}:
        value, canonical = quantity(expected, unit)
    elif kind == 'text':
        try:
            value, canonical = quantity(expected, unit)
        except ValueError:
            return (expected.strip(), kind, unit.strip())
        if not (unit.strip() or (canonical and canonical in {g[0] for g in GROUPS}) or '%' in expected or any((x in norm(expected) for x in SCALES))):
            return (expected.strip(), kind, unit.strip())
        kind = 'number'
    else:
        return (expected.strip(), kind, unit.strip())
    if kind in {'count', 'year'} and value != value.to_integral_value():
        raise ValueError('Noninteger year/count')
    return (decimal_text(value), kind, canonical)


def infer_currency_observation(value, unit, reference_unit, quotes):
    """Complete a scale-only monetary unit only when actual quoted money proves it."""
    currency = unit_info(reference_unit)[0]
    markers = {'USD':r'\$|\busd\b|\bdollars?\b','INR':r'₹|\binr\b|\brupees?\b'}
    if currency not in markers:
        return value, unit
    scales = {**SCALES, 'k':'1000','m':'1000000','b':'1000000000','t':'1000000000000'}
    match = re.fullmatch('('+NUMBER+r')\s*([a-z]+)?', norm(value))
    label = norm(unit)
    if not match or label not in {'', *scales}:
        return value, unit
    embedded = match[2] or ''
    if embedded and embedded not in scales:
        return value, unit
    if embedded and label and scales[embedded] != scales[label]:
        return value, unit
    scale = embedded or label
    if scale not in scales:
        return value, unit
    candidate = Decimal(match[1].replace(',','')) * Decimal(scales[scale])
    for quote in quotes:
        text = re.sub(r'\busd\s+(?=[0-9])', '$', norm(quote))
        text = re.sub(r'\binr\s+(?=[0-9])', '₹', text)
        for mention in MENTION.finditer(text):
            try:
                if quantity(mention[0]) == (candidate, currency):
                    return decimal_text(candidate), currency
            except ValueError:
                pass
    return value, unit
