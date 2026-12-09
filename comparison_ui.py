"""Optional comparison beside a raw external-model answer."""
import streamlit as st

from .comparison import run_geometry_check
from .evidence_ui import render_evidence


def render_independent_check(media, prior, question, depth_info, original, signature):
    st.subheader('Independent geometry check')
    st.caption('Keep the original model answer and compare it with an independently measured estimate. '
               'Disagreement is a diagnostic, not ground-truth accuracy or confidence.')
    key = (signature,original.value,original.unit,original.raw_text)
    automatic = False
    if not prior.strip():
        automatic = st.checkbox('Use an assumed automatic reference for the independent check',key='independent_automatic')
    if automatic:
        key += ('automatic_reference',)
    if st.button('Check with frame geometry',disabled=media is None):
        with st.spinner('Measuring the selected objects independently...'):
            options = {'automatic_reference': True} if automatic else {}
            outcome = run_geometry_check(media,prior.strip(),question.strip(),depth_info.strip(),original,**options)
        st.session_state['geometry_check'] = {'key':key,'outcome':outcome}
    saved = st.session_state.get('geometry_check')
    if not saved or saved['key']!=key:
        return
    outcome = saved['outcome']
    if outcome['error']:
        st.warning('Independent check unavailable. The original model answer is preserved. '+outcome['error'])
        return
    geometry = outcome['answer']
    if not geometry.evidence or geometry.evidence.get('used_fallback',True):
        st.warning('Independent measurement unavailable. The original model answer is preserved; '
                   'a fallback is not a measured comparison.')
    else:
        left,right = st.columns(2)
        left.metric('Original model answer',f'{original.value:g} {original.unit or ""}'.strip()
                    if original.ok else 'Unavailable')
        right.metric('Independent estimate',f'{geometry.value:.4g} {geometry.unit or ""}'.strip())
        comparison = outcome['comparison']
        if comparison['relative_disagreement'] is not None:
            st.metric('Relative disagreement',f'{comparison["relative_disagreement"]:.1%}',
                      help='Absolute answer difference divided by the independent estimate, after unit conversion.')
        else:
            st.info(comparison['reason'])
    render_evidence(media,geometry,key_prefix='independent')
