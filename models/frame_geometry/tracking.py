"""Conservative reference eligibility and joint two-instance association."""
from itertools import permutations

import numpy as np

from . import measure as M

BOUNDARY_MARGIN = .01


def multiple_instances(boxes,scores):
    threshold = max(M.ABS_MIN_SCORE,M.REL_MIN_SCORE*float(np.quantile(scores.max(1),.9)))
    return any(M._iou(frame[a],frame[b])<.3 for frame,confidence in zip(boxes,scores)
               for a,b in permutations(np.flatnonzero(confidence>=threshold),2))


def reference_track(ctx, obj):
    qi = ctx.qindex.get(obj['query'])
    if ctx.dets is None or qi is None:
        return None, {'reason': 'not_detected', 'rejected_candidates': []}
    boxes, scores, _ = ctx._exclusive_scores(qi)
    scores = scores.copy()
    original_scores = scores.copy()
    peak = float(np.quantile(scores.max(1), .9))
    threshold = max(M.ABS_MIN_SCORE, M.REL_MIN_SCORE * peak)
    rejected, ambiguous = [], False
    for f in range(len(boxes)):
        candidates = np.flatnonzero(scores[f] >= threshold)
        requested = None
        if obj.get('spatial') and len(candidates):
            requested = candidates[M._spatial_pick(boxes[f,candidates], scores[f,candidates],
                                                  obj['spatial'], ctx.w, ctx.h)]
        eligible = []
        for k, box in enumerate(boxes[f]):
            if scores[f,k] <= 0:
                continue
            reason = None
            if scores[f,k] < threshold:
                reason = 'low_detection_score'
            elif box[2] <= box[0] or box[3] <= box[1]:
                reason = 'degenerate_box'
            elif (box[0] <= BOUNDARY_MARGIN * ctx.w or box[1] <= BOUNDARY_MARGIN * ctx.h
                  or box[2] >= (1-BOUNDARY_MARGIN)*ctx.w or box[3] >= (1-BOUNDARY_MARGIN)*ctx.h):
                reason = 'clipped_at_image_boundary'
            elif requested is not None and k != requested:
                reason = 'not_requested_spatial_instance'
            if reason:
                rejected.append({'frame_index': int(ctx.dets['frame_idx'][f]), 'time_s': float(ctx.t[f]),
                                 'box': box.tolist(), 'score': float(scores[f,k]), 'reason': reason,
                                 'query': obj['query']})
                scores[f,k] = 0
            else:
                eligible.append(k)
        if not obj.get('spatial'):
            ambiguous |= any(M._iou(boxes[f,a], boxes[f,b]) < .3
                             for a,b in permutations(eligible,2))
    order = np.argsort(-scores, axis=1)
    filtered_boxes = np.take_along_axis(boxes, order[:,:,None], axis=1)
    filtered_scores = np.take_along_axis(scores, order, axis=1)
    track, info = M.build_track(filtered_boxes, filtered_scores, ctx.t, spatial=None, w=ctx.w, h=ctx.h)
    info.update(rejected_candidates=rejected, instance_ambiguous=bool(ambiguous),
                multiple_instances=multiple_instances(boxes,original_scores),
                selected_spatial=obj.get('spatial'), query=obj['query'], boundary_margin=BOUNDARY_MARGIN)
    if track is None and any('clipped' in r['reason'] for r in rejected):
        info['reason'] = 'reference_clipped'
    return track, info


def paired_tracks(boxes, scores, t, width, height):
    """Joint Viterbi assignments; score rank never defines object identity."""
    peak = float(np.quantile(scores.max(1), .9))
    threshold = max(M.ABS_MIN_SCORE, M.REL_MIN_SCORE * peak)
    frames, states = [], []
    for f in range(len(t)):
        valid = np.flatnonzero(scores[f] >= threshold)
        pairs = [(a,b) for a,b in permutations(valid,2) if M._iou(boxes[f,a],boxes[f,b]) < .3]
        if not frames:
            pairs = [(a,b) for a,b in pairs if M._centers(boxes[f,a])[0] < M._centers(boxes[f,b])[0]]
        if pairs:
            frames.append(f)
            states.append(np.array(pairs))
    if not frames or peak < M.MIN_DETECTED_PEAK:
        return [None,None], {'reason': 'two_instances_not_detected', 'ambiguous': True}
    cost = -np.log(np.clip(scores[frames[0],states[0]], 1e-6,1)).sum(1)
    back = []
    for i in range(1,len(frames)):
        old = boxes[frames[i-1],states[i-1]]
        new = boxes[frames[i],states[i]]
        dist = np.linalg.norm(M._centers(old)[:,None] - M._centers(new)[None,:], axis=-1)
        size = np.sqrt(M._area(old))[:,None] + 1
        shape = np.abs(np.log(M._area(new)[None,:] / M._area(old)[:,None]))
        transitions = ((1.5*dist/size) + shape).sum(-1)
        total = cost[:,None] + transitions
        previous = np.argmin(total,axis=0)
        cost = total[previous,np.arange(len(previous))] - np.log(np.clip(scores[frames[i],states[i]],1e-6,1)).sum(1)
        back.append(previous)
    path = [int(np.argmin(cost))]
    for previous in reversed(back):
        path.append(int(previous[path[-1]]))
    path.reverse()
    chosen = np.array([states[i][k] for i,k in enumerate(path)])
    fi = np.array(frames)
    tracks = [{'t':t[fi].copy(), 'box':boxes[fi,chosen[:,j]].copy(),
               'score':scores[fi,chosen[:,j]].copy()} for j in (0,1)]
    center_gap = np.linalg.norm(M._centers(tracks[0]['box'])-M._centers(tracks[1]['box']),axis=1)
    sizes = np.minimum(np.sqrt(M._area(tracks[0]['box'])),np.sqrt(M._area(tracks[1]['box'])))
    period = np.median(np.diff(t)) if len(t)>1 else 1
    ambiguous = bool(np.any(center_gap < 1.5*sizes) or np.any(np.diff(t[fi])>3*period))
    return tracks, {'ambiguous':ambiguous, 'n_frames':len(fi), 'joint_association':True,
                    'missing_pair_frames':len(t)-len(fi), 'initial_order':'left / right'}
