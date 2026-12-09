"""Optional catalog hypotheses, never measured or universally exact object sizes."""
import numpy as np

from . import measure as M
from .parse import parse_prior
from .tracking import reference_track

# Deliberately small. These nominal sizes are explicit hypotheses, not recognition of
# a particular person's height or a certified ball type. No furniture-size guesses.
CATALOG = (
    dict(query='person', assumed_size_m=1.7, dimension='height',
         limitation='Assumes a standing person is 1.7 m tall; actual height and pose are unknown.'),
    dict(query='tennis ball', assumed_size_m=.067, dimension='diameter',
         limitation='Assumes this is a tennis ball with diameter 0.067 m; its actual type and size are unverified.'),
)


def select_reference(context, targets, *, paired_target=False):
    """Return one assumed parsed prior and a fully serializable selection record."""
    diagnostic = dict(selected=None, candidates=[], reason='no_eligible_reference')
    target_tracks = (context.pair(targets[0])[0] if paired_target
                     else [context.track(obj)[0] for obj in targets])
    accepted = []
    for item in CATALOG:
        candidate = dict(item)
        diagnostic['candidates'].append(candidate)
        if any(obj['query'] == item['query'] for obj in targets):
            candidate['reason'] = 'same_query_as_target'
            continue
        track, info = reference_track(context, dict(query=item['query'], spatial=None))
        candidate['selection'] = info
        if track is None or info.get('instance_ambiguous'):
            candidate['reason'] = info.get('reason') or 'ambiguous_reference'
            continue
        width = track['box'][:, 2] - track['box'][:, 0]
        height = track['box'][:, 3] - track['box'][:, 1]
        if (len(track['t']) < .6 * len(context.t)
                or min(float(np.median(width)), float(np.median(height))) < 16):
            candidate['reason'] = 'insufficient_reference_support_or_pixels'
            continue
        ratios = height / width
        plausible = ratios >= 2 if item['query'] == 'person' else (ratios >= .8) & (ratios <= 1.25)
        if np.mean(plausible) < .9:
            candidate['reason'] = 'reference_shape_or_pose_unsupported'
            continue
        overlaps = any(M._iou(box, other_box) > .5
                       for other in target_tracks if other is not None
                       for t, box in zip(track['t'], track['box'])
                       for other_t, other_box in zip(other['t'], other['box']) if abs(t-other_t) < 1e-9)
        if overlaps:
            candidate['reason'] = 'overlaps_target_instance'
            continue
        extent = float(np.median(M.size_px_series(track['box'], item['dimension'])))
        candidate.update(reason=None, scale_m_per_px=item['assumed_size_m'] / extent,
                         median_detection_score=float(np.median(track['score'])))
        accepted.append(candidate)
    if not accepted:
        return [], diagnostic
    scales = [item['scale_m_per_px'] for item in accepted]
    if max(scales) / min(scales) > 1.25:
        diagnostic['reason'] = 'candidate_scales_disagree'
        return [], diagnostic
    chosen = max(accepted, key=lambda item: item['median_detection_score'])
    diagnostic.update(selected=chosen, reason=None)
    prior = f"{chosen['dimension']} of {chosen['query']} = {chosen['assumed_size_m']} m"
    diagnostic['assumed_prior'] = prior
    diagnostic['source'] = 'built-in nominal-size hypothesis; not user-supplied or measured'
    return parse_prior(prior), diagnostic
