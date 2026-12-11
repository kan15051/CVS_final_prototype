"""Streamlit presentation for optional, solver-recorded measurement evidence."""
import json
from pathlib import Path

import streamlit as st

from .evidence import calculation_steps, evidence_frames, frame_observations, render_frame_pair, measurement_summary
from .media import MediaInput


@st.cache_data(show_spinner=False, max_entries=24)
def _frame_pair(path, kind, frame_index, dimensions, observations, file_version):
    # Include file size/mtime in the cache identity, not just its pathname.
    evidence = {"detector_size": dimensions, "tracks": [
        {"role": obs["role"], "query": obs["query"], "instance": obs["instance"],
         "observations": [obs]} for obs in observations
    ]}
    return render_frame_pair(MediaInput(kind, Path(path)), evidence, frame_index)


def _pair(media, evidence, frame_index):
    stat = media.path.stat()
    return _frame_pair(str(media.path.resolve()), media.kind, frame_index,
                       evidence["detector_size"], frame_observations(evidence, frame_index),
                       (stat.st_size, stat.st_mtime_ns))


def render_evidence(media, answer, key_prefix='evidence'):
    """Answer first: what happened, the boxes, the calculation. Everything else is folded away."""
    st.subheader("Measurement evidence")
    evidence = answer.evidence
    if evidence is None:
        st.info("This model does not provide geometric measurement evidence. "
                "Select Frame geometry to inspect measured boxes and calibration.")
        return

    fallback = evidence["used_fallback"]
    prior_info = evidence.get('prior_tracks', [])
    automatic = evidence.get('automatic_reference')

    # 1. What happened, plus any warning that changes how far the answer can be trusted.
    st.markdown('**Result explanation**')
    st.write(measurement_summary(evidence, answer.unit))
    _status(evidence, fallback)
    if automatic:
        selected = automatic.get('selected')
        if selected:
            st.warning(f"Estimated using an assumed reference size: {selected['query']} = "
                       f"{selected['assumed_size_m']:g} m. {selected['limitation']} "
                       "Provide a measured prior to replace this assumption.")
        else:
            st.info('Automatic reference unavailable: '+automatic['reason'].replace('_',' ')+'. Provide a measured prior.')
    if any(p.get('instance_ambiguous') for p in prior_info):
        st.warning('Several complete reference instances are plausible. Inspect the selected object; '
                   'specify e.g. height of person on the left = 1.8 m when that is the intended reference.')
    if any('ruler_tick_prior' in str(p.get('reason')) for p in prior_info):
        st.info('Ruler calibre is tick spacing, not whole-ruler length. Provide a known whole-object '
                'measurement; tick-spacing calibration is not supported in this phase.')
    if evidence.get('pair_tracking',{}).get('ambiguous'):
        st.warning('Two-object identity is uncertain around close encounters or missing observations. '
                   'Per-instance depth must not be trusted in this case.')

    # 2. The boxes the answer was measured from.
    rejected = [r for p in prior_info for r in p.get('rejected_candidates',[])]
    preview_evidence = evidence
    if rejected and st.checkbox('Also show rejected reference boxes (gray)', key=f'{key_prefix}_show_rejected'):
        extra = [{'role':'rejected reference','query':r['query'],'instance':0,
                  'observations':[dict(r,used=False)]} for r in rejected
                 if r['reason']!='low_detection_score']
        preview_evidence = dict(evidence,tracks=evidence.get('tracks',[])+extra)
    frame_index = _frames(media, evidence, preview_evidence, key_prefix)

    # 3. How the number was calculated.
    st.markdown("**Why no measurement is available**" if fallback else "**How this answer was calculated**")
    times = evidence["question_spec"].get("times", {})
    if times:
        st.caption("Requested times (seconds; start/end refer to the track): " +
                   ", ".join(f"{key} = {value}" for key, value in times.items()))
    for step in calculation_steps(evidence, answer.unit):
        st.markdown(step)

    # 4. Everything else, for whoever wants to check it.
    with st.expander("Technical details (detection, calibration, tables, raw record)"):
        _technical_details(evidence, prior_info, rejected, automatic, frame_index, key_prefix)


def _status(evidence, fallback):
    if fallback:
        st.warning(f"Fallback answer — not a measured result. Reason: {evidence['reason']}. "
                   "Any available boxes below are diagnostic only.")
        reason = evidence.get("reason") or ""
        if reason == "prior_parse_failed":
            st.info("Enter the known object's quantity, value and unit in Prior, for example: "
                    "length of ruler = 3 m. You can also write length of ruler 3 m.")
        elif reason.startswith("question_parse_failed"):
            st.info("Ask for a measurable quantity and name the object, for example: "
                    "What is the length of the boat in cm?")
    elif evidence["method"] == "depth_info":
        st.info("Answer from supplied depth information. No image measurement was used.")
    elif evidence.get('calibration_status') == 'assumed_reference_size':
        st.caption('This is an assumption-based estimate. Depth and camera assumptions are listed in Technical details.')
    elif evidence.get('calibration_status') == 'same_depth_2d':
        st.info('2D estimate — assumes the target and reference are at comparable depth '
                'with the measured extent parallel to the image plane.')
    elif evidence.get('calibration_status') in ('assumed_focal_length','assumption_based_depth'):
        st.warning('Estimate with camera/depth assumptions — not a fully depth-calibrated measurement.')
    else:
        st.success("Measured from selected frame tracks")


def _frames(media, evidence, preview_evidence, key_prefix):
    """Before/after frame pair (and motion endpoints). Returns the inspected frame, or None."""
    frames = evidence_frames(preview_evidence)
    retained = evidence_frames(evidence, retained_only=True)
    if not frames:
        return None
    default_frame = retained[len(retained) // 2] if retained else frames[0]
    frame_index = st.selectbox(
        "Inspect source frame", frames, index=frames.index(default_frame),
        format_func=lambda f: f"Frame {f} · {f / evidence['fps']:.3f} s",
        key=f"{key_prefix}_source_frame",
    )
    try:
        before, after = _pair(media, preview_evidence, frame_index)
        left, right = st.columns(2)
        left.image(before, caption="Before · original source frame", width="stretch")
        right.image(after, caption="After · selected detection boxes", width="stretch")
        st.caption("Blue: target · Brown: reference · Gray: excluded. Box scores describe object matching, "
                   "not confidence in physical accuracy. No box means no selected observation at this frame.")
        if (media.kind == "video" and len(retained) > 1
                and (evidence["question_spec"]["kind"] in {"speed", "accel", "path", "displacement", "orbit"}
                     or evidence.get('temporal_support'))):
            with st.expander("Motion interval · first and last retained target observations"):
                start, end = st.columns(2)
                for col, frame, label in ((start, retained[0], "Start"), (end, retained[-1], "End")):
                    _, annotated = _pair(media, preview_evidence, frame)
                    col.image(annotated, caption=f"{label} · frame {frame} · {frame / evidence['fps']:.3f} s",
                              width="stretch")
                st.caption("These are track endpoints. A question's explicit interval or local fit may use "
                           "only part of this track; the calculation below identifies the requested times.")
    except Exception as exc:
        st.warning(f"Could not render the evidence preview: {exc}. "
                   "The numeric answer and recorded measurements remain available below.")
    return frame_index


def _technical_details(evidence, prior_info, rejected, automatic, frame_index, key_prefix):
    st.caption(f"Detection source: {evidence.get('detection_source', 'unknown')} "
               f"· Method: {evidence['method']}")
    if evidence.get('calibration_status'):
        st.caption('Calibration: '+evidence['calibration_status'].replace('_',' '))
    if evidence.get('assumptions'):
        st.markdown('**Assumptions:** '+', '.join(dict.fromkeys(evidence['assumptions'])).replace('_',' '))
    if frame_index is not None:
        st.markdown(f'**Boxes at frame {frame_index}** (pixel dimensions refer to detector resolution)')
        st.dataframe([
            {"Role": obs["role"], "Object": obs["query"], "Instance": obs["instance"],
             "Frame": obs["frame_index"], "Time (s)": obs["time_s"],
             "Box (x1, y1, x2, y2 px)": ", ".join(f"{v:.2f}" for v in obs["box"]),
             "Detection score": round(obs["score"], 3), "Retained track": obs["used"]}
            for obs in frame_observations(evidence, frame_index)
        ], hide_index=True, width="stretch")
    if prior_info:
        st.markdown('**Reference selection**')
        st.dataframe([{'Object':p.get('query','reference'), 'Selected instance':p.get('selected_spatial') or 'automatic',
                       'Status':p.get('reason') or ('accepted' if 'px_quantity' in p else 'not used'),
                       'Ambiguous instance':p.get('instance_ambiguous',False),
                       'Rejected candidates':len(p.get('rejected_candidates',[])),
                       'Pixel quantity':p.get('px_quantity')} for p in prior_info],hide_index=True,width='stretch')
    if rejected:
        st.markdown('**Rejected reference candidates and reasons**')
        st.dataframe([dict(r,box=', '.join(f'{v:.2f}' for v in r['box'])) for r in rejected],
                     hide_index=True,width='stretch')
    if automatic:
        st.markdown('**Automatic reference candidates and assumptions**')
        st.json(automatic, expanded=False)
    if evidence.get('depth_provenance'):
        st.markdown('**Depth support**')
        st.dataframe([{'Role':p.get('role','supplied'),'Object':p.get('query','target'),
                       'Instance':p.get('spatial') or 'unspecified','Depth source':p['status'],
                       'Depth values (m)':', '.join(str(e['d']) for e in p.get('entries',[]))}
                      for p in evidence['depth_provenance']],hide_index=True,width='stretch')
    if evidence.get('temporal_support'):
        st.markdown('**Temporal support**')
        st.write(evidence['temporal_support'])
    if evidence.get('distance_spread'):
        spread = evidence['distance_spread']
        st.caption(f"Matched-frame separation: {spread['observations']} observations; "
                   f"10–90% range {spread['p10_si']:.4g}–{spread['p90_si']:.4g} m. "
                   'This is observed variation, not a confidence interval.')
    diagnostic = evidence.get("visibility_filter", {})
    if diagnostic.get("reason") == "applied":
        before = diagnostic["original_range_s"]
        after = diagnostic["retained_range_s"]
        st.info(f"Visibility filtering: {diagnostic['original_frames']} → {diagnostic['retained_frames']} "
                f"target observations. Original interval {before[0]:.3g}–{before[1]:.3g} s; "
                f"retained interval {after[0]:.3g}–{after[1]:.3g} s. Reference calibration keeps its own track.")
    st.markdown('**Recorded calculation and tracks**')
    st.json(evidence, expanded=False)
    st.download_button("Download measurement evidence", json.dumps(evidence, indent=2),
                       file_name="measurement-evidence.json", mime="application/json",key=f'{key_prefix}_download')
