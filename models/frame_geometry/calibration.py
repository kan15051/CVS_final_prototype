"""Calibration support and depth provenance, independent of detector execution."""
import numpy as np

from .parse import clean_object, depth_match_score


def depth_values(obj, entries, track, ambiguous=False):
    candidates = []
    for entry in entries:
        name = clean_object(entry['name'])
        match = depth_match_score(obj['query'], name['query'].split())
        if match >= .3:
            candidates.append((entry,name.get('spatial'),match))
    spatial = obj.get('spatial')
    if spatial:
        exact = [c for c in candidates if c[1] == spatial]
        if ambiguous and not exact:
            return None, {'status':'ambiguous_depth_instance'}
        candidates = exact or [c for c in candidates if c[1] is None]
    elif any(c[1] is not None for c in candidates):
        return None, {'status':'ambiguous_depth_instance'}
    if not candidates:
        return None, {'status':'missing_depth'}
    best = max(c[2] for c in candidates)
    candidates = [c for c in candidates if c[2] == best]
    names = {c[0]['name'] for c in candidates}
    if len(names) != 1 or (ambiguous and not spatial):
        return None, {'status':'ambiguous_depth_instance','names':sorted(names)}
    selected = [c[0] for c in candidates]
    if any(not np.isfinite(e['d']) or e['d'] <= 0 for e in selected):
        return None, {'status':'invalid_depth'}
    timed = sorted((e['t'],e['d']) for e in selected if e['t'] is not None)
    times = track['t']
    info = {'entries':selected, 'assumptions':[]}
    for t in {x[0] for x in timed}:
        if len({d for tt,d in timed if tt == t}) > 1:
            return None, dict(info,status='conflicting_depth_anchors')
    if len({x[0] for x in timed}) >= 2:
        if times[0] < timed[0][0]-1e-9 or times[-1] > timed[-1][0]+1e-9:
            return None, dict(info,status='outside_depth_support')
        info['assumptions'].append('linear_depth_interpolation_between_anchors')
        return np.interp(times,[x[0] for x in timed],[x[1] for x in timed]), dict(info,status='provided_interpolation')
    if timed:
        if any(abs(float(t)-timed[0][0])>1e-9 for t in times):
            info['assumptions'].append('constant_depth_from_single_timed_anchor')
            status = 'assumed_constant_from_single_anchor'
        else:
            status = 'provided_at_requested_time'
        return np.full(len(times),timed[0][1]), dict(info,status=status)
    if len(times)>1:
        info['assumptions'].append('constant_supplied_depth_over_track')
    if len({e['d'] for e in selected})>1:
        return None, dict(info,status='conflicting_depth_anchors')
    return np.full(len(times),float(np.median([e['d'] for e in selected]))), dict(info,status='provided_constant')


def gap_limit(times):
    return max(.25,3*float(np.median(np.diff(times)))) if len(times)>1 else .25


def align_dynamic(tracks, reference, prior_spec, target_spec):
    """Crop both fits and samples to supported overlap; never extrapolate a prior."""
    pt = prior_spec.get('times',{})
    qt = target_spec.get('times',{})
    if isinstance(pt.get('t'),(int,float)) and qt.get('t') != pt['t']:
        return None, None, {'reason':'instantaneous_prior_requires_matching_time'}
    all_tracks = tracks + [reference]
    lo = max(float(tr['t'][0]) for tr in all_tracks)
    hi = min(float(tr['t'][-1]) for tr in all_tracks)
    for times in (pt,qt):
        for key in ('t1','t2','t'):
            value = times.get(key)
            if isinstance(value,(int,float)) and not lo-1e-9 <= value <= hi+1e-9:
                return None,None,{'reason':'requested_time_outside_shared_support'}
        if isinstance(times.get('t1'),(int,float)):
            lo = max(lo,times['t1'])
        if isinstance(times.get('t2'),(int,float)):
            hi = min(hi,times['t2'])
    if hi <= lo:
        return None,None,{'reason':'no_shared_dynamic_interval'}
    cropped = []
    for tr in all_tracks:
        keep = (tr['t']>=lo-1e-9)&(tr['t']<=hi+1e-9)
        cut = {k:v[keep] for k,v in tr.items()}
        if len(cut['t']) < 2 or np.any(np.diff(cut['t'])>gap_limit(tr['t'])+1e-9):
            return None,None,{'reason':'insufficient_contiguous_dynamic_support'}
        cropped.append(cut)
    if len(cropped[-1]['t']) < 5:
        return None,None,{'reason':'dynamic_prior_track_too_short'}
    shared = set(cropped[0]['t'])
    for tr in cropped[1:]:
        shared &= set(tr['t'])
    if len(shared)<2:
        return None,None,{'reason':'insufficient_shared_observations'}
    return cropped[:-1],cropped[-1],{'interval_s':[lo,hi], 'shared_frames':len(shared),
                                    'reference_frames':len(cropped[-1]['t'])}


def distance_spread(views, scale=1.):
    if len(views)!=2:
        return None
    common, a, b = np.intersect1d(views[0].t,views[1].t,return_indices=True)
    if not len(common):
        return None
    values = np.linalg.norm(views[0].pos[a]-views[1].pos[b],axis=1)*scale
    return {'observations':len(common),'median_si':float(np.median(values)),
            'p10_si':float(np.quantile(values,.1)),'p90_si':float(np.quantile(values,.9)),
            'interval_s':[float(common[0]),float(common[-1])]}
