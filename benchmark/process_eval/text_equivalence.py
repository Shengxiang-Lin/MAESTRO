"""Conservative surface equivalence; no entity-specific alias table."""
import re
from .references import normalized

def surface_equivalent(expected, observed):
    a,b=normalized(expected),normalized(observed)
    if a==b:return True
    # The reference supplies only a Latin name. A CJK spelling annotation adds
    # no reference attribute; never discard attributes on both sides or numbers.
    plain=r'[a-z]+(?:[ .\-]+[a-z]+){1,4}'
    annotated=r'('+plain+r')\(([\u3400-\u9fff\u00b7 ]+)\)'
    for base,extra in ((a,b),(b,a)):
        match=re.fullmatch(annotated,extra)
        if re.fullmatch(plain,base) and match and match[1]==base:return True
    return False

DIRECTIONS=dict(zip('n nne ne ene e ese se sse s ssw sw wsw w wnw nw nnw'.split(), ['north','northnortheast','northeast','eastnortheast','east','eastsoutheast','southeast','southsoutheast','south','southsouthwest','southwest','westsouthwest','west','westnorthwest','northwest','northnorthwest']))
DIRECTIONS.update({v:v for v in list(DIRECTIONS.values())})

def surface_comparison(expected, observed):
    if surface_equivalent(expected,observed):return 1
    a,b=(DIRECTIONS.get(re.sub(r'[\s-]','',normalized(v))) for v in (expected,observed))
    if a is not None and b is not None:return int(a==b)
    return None
