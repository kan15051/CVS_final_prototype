"""Independent geometry diagnostics; never replace or reload the original model."""
import math

from .models import build_model
from .models.frame_geometry.parse import KIND_DIM, parse_question, unit_to_si


def compare_answers(original, geometry, question):
    result = {'relative_disagreement':None,'reason':None}
    if not geometry.evidence or geometry.evidence.get('used_fallback',True):
        return dict(result,reason='Independent measurement unavailable; fallback values are not compared.')
    if any(a.value is None or not math.isfinite(a.value) for a in (original,geometry)):
        return dict(result,reason='A numeric answer is missing or non-finite.')
    dimension = KIND_DIM.get(parse_question(question).get('kind'))
    if dimension is None:
        return dict(result,reason='Question quantity could not be established.')
    original_factor,original_ok = unit_to_si(original.unit,dimension)
    geometry_factor,geometry_ok = unit_to_si(geometry.unit,dimension)
    if not original_ok or not geometry_ok:
        return dict(result,reason='Units are missing, incompatible or uncertain; no numeric comparison was made.')
    a,b = original.value*original_factor,geometry.value*geometry_factor
    if b == 0:
        return dict(result,reason='Relative disagreement is undefined for a zero independent estimate.')
    return dict(result,relative_disagreement=abs(a-b)/abs(b),original_si=a,geometry_si=b)


def run_geometry_check(media, prior, question, depth_info, original, *, automatic_reference=False):
    try:
        # This model uses the detector worker. It does not occupy/replace ModelSlot.
        options = {'automatic_reference': True} if automatic_reference else {}
        geometry = build_model('Frame geometry').answer(media,prior,question,depth_info, **options)
        return {'answer':geometry,'error':None,'comparison':compare_answers(original,geometry,question)}
    except Exception as exc:
        return {'answer':None,'error':f'{type(exc).__name__}: {exc}',
                'comparison':{'relative_disagreement':None,'reason':'Independent check failed.'}}
