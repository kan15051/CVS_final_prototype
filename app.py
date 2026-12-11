"""Physics QA prototype.

    streamlit run prototype/app.py        (from CVS_final_project/, in the `quantiphy` conda env)

Pick a QuantiPhy validation question or upload your own video/picture, give a prior (a known
physical quantity) and a question, and the selected model answers with a number.
"""
import math
import sys
import time
import traceback
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st  # noqa: E402

from prototype import dataset  # noqa: E402
from prototype._paths import QUANTIPHY_ROOT  # noqa: E402
from prototype.media import (IMAGE_EXTS, VIDEO_EXTS, MediaInput, browser_playable, kind_from_path,  # noqa: E402
                             probe_fps, save_upload)
from prototype.models import DESCRIPTIONS, available_models, question_unit  # noqa: E402
from prototype.runtime import ModelSlot, is_out_of_memory  # noqa: E402
from prototype.evidence_ui import render_evidence  # noqa: E402
from prototype.comparison_ui import render_independent_check  # noqa: E402

st.set_page_config(page_title="Physics QA prototype", layout="wide")


# ── cached resources ────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def model_slot():
    # One slot for the whole server: switching models unloads the previous one first.
    return ModelSlot()


@st.cache_data(show_spinner=False)
def get_validation():
    return dataset.load_validation()


@st.cache_data(show_spinner="Preparing video preview...")
def playable(path):
    return str(browser_playable(path))


@st.cache_data(show_spinner=False, ttl=60)
def get_local_videos():
    return {k: str(v) for k, v in dataset.local_validation_videos().items()}


def fmt(x):
    return "—" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.4g}"


# ── sidebar ─────────────────────────────────────────────────────
st.sidebar.title("Physics QA")
models = available_models()
model_name = st.sidebar.selectbox("Model", models, help="Registered in prototype/models/")
st.sidebar.caption(DESCRIPTIONS.get(model_name, ""))
slot = model_slot()
with st.sidebar.container(border=True):
    gpu = slot.gpu_status()
    st.caption(f"Loaded: **{slot.name or 'none'}**")
    if gpu:
        cap = f" (cap {slot.vram_cap_gb:.1f} GB)" if slot.vram_cap_gb else ""
        st.caption(f"GPU memory used by this app: {gpu[0]:.1f} / {gpu[1]:.1f} GB{cap}")
    if slot.name and st.button("Unload model"):
        slot.unload()
        st.rerun()
source = st.sidebar.radio(
    "Input", ["QuantiPhy validation", "Upload my own"], index=0 if QUANTIPHY_ROOT.is_dir() else 1,
)

st.title("Physics quantity QA")
media = None
prior = question = depth_info = ""
ground_truth = None
ground_truth_unit = None
automatic_reference = False
item_key = None

# ── input: QuantiPhy validation ─────────────────────────────────
if source == "QuantiPhy validation":
    try:
        df = get_validation()
    except Exception as exc:
        st.error(f"Could not load the QuantiPhy validation questions: {exc}")
        st.stop()
    videos = get_local_videos()
    if not videos:
        st.warning("No validation videos found under QuantiPhy/data/validation/.")
        if st.button("Download validation videos from Hugging Face"):
            with st.spinner("Downloading..."):
                dataset.download_validation_videos()
            get_local_videos.clear()
            st.rerun()
        st.stop()

    with st.sidebar:
        types = sorted(df["inference_type"].dropna().unique())
        chosen_types = st.multiselect("Inference type", types, default=types,
                                      help="S = static, D = dynamic; prior type then question type")
    sub = df[df["inference_type"].isin(chosen_types) & df["video_id"].isin(videos)]
    if sub.empty:
        st.info("No questions match the filter.")
        st.stop()

    counts = sub.groupby("video_id", sort=False).agg(n=("id", "size"), vtype=("video_type", "first"))
    col_v, col_q = st.columns([1, 2])
    video_id = col_v.selectbox(
        "Video", list(counts.index),
        format_func=lambda v: f"{v}  ·  {counts.loc[v, 'vtype']}  ·  {counts.loc[v, 'n']} q",
    )
    rows = sub[sub["video_id"] == video_id]
    qid = col_q.selectbox(
        "Question", list(rows["id"]),
        format_func=lambda i: f"[{rows.set_index('id').loc[i, 'inference_type']}] "
                              f"{rows.set_index('id').loc[i, 'question']}",
    )
    row = rows.set_index("id").loc[qid]

    left, right = st.columns([3, 2])
    with left:
        st.video(playable(videos[video_id]))
    with right:
        st.caption(f"Question id {qid} · {row['video_source']} · type {row['video_type']}")
        fps = st.number_input("FPS", value=float(row["fps"]), min_value=0.0, step=1.0, key=f"fps_{qid}")
        prior = st.text_area("Prior (known quantity)", value=str(row["prior"]), key=f"prior_{qid}", height=80)
        depth_default = "" if row["depth_info"] is None or str(row["depth_info"]) == "nan" else str(row["depth_info"])
        depth_info = st.text_area("Depth info (optional)", value=depth_default, key=f"depth_{qid}", height=80)
        question = st.text_area("Question", value=str(row["question"]), key=f"question_{qid}", height=80)
    media = MediaInput("video", Path(videos[video_id]), fps)
    ground_truth = float(row["ground_truth_posterior"])
    # GT belongs to the original dataset question, even if the editable question changes.
    ground_truth_unit = question_unit(str(row["question"]))
    item_key = f"val:{qid}"

# ── input: upload ───────────────────────────────────────────────
else:
    exts = sorted(e.lstrip(".") for e in VIDEO_EXTS | IMAGE_EXTS)
    upload = st.file_uploader("Video or picture", type=exts)
    left, right = st.columns([3, 2])
    if upload is not None:
        path = save_upload(upload.name, upload.getvalue())
        kind = kind_from_path(path)
        with left:
            if kind == "video":
                st.video(playable(str(path)))
            else:
                st.image(str(path), width="stretch")
        fps = None
        with right:
            if kind == "video":
                detected = probe_fps(path)
                fps = st.number_input("FPS", value=float(detected or 30.0), min_value=0.0, step=1.0,
                                      help=f"Auto-detected: {fmt(detected)}", key=f"fps_{path.stem}")
        media = MediaInput(kind, path, fps)
        item_key = f"upload:{path.name}"
    with right:
        prior = st.text_area("Prior (known quantity)", placeholder="e.g. length of boat = 3.62m", height=80)
        depth_info = st.text_area("Depth info (optional)", placeholder="e.g. distance_boat_camera = 11.8 m",
                                  height=80)
        question = st.text_area("Question", placeholder="e.g. What is the width of the pier in meters?",
                                height=80)

# ── answer ──────────────────────────────────────────────────────
if source == 'Upload my own' and model_name == 'Frame geometry':
    automatic_reference = st.checkbox('Find an automatic reference when Prior is empty', value=False)
    if automatic_reference:
        st.caption('Assumes a standing person is 1.7 m tall or a tennis ball is 0.067 m across. '
                   'These sizes are unverified. A typed prior takes precedence; missing or ambiguous references give no measurement.')

st.divider()
signature = (model_name, item_key, prior, question, depth_info, getattr(media, "fps", None))
if automatic_reference:
    signature += ('automatic_reference',)
ready = media is not None and question.strip()
if st.button("Answer", type="primary", disabled=not ready):
    st.session_state.pop('geometry_check',None)
    try:
        started = time.perf_counter()
        if slot.name != model_name:
            with st.spinner(f"Loading {model_name}" + (f" (unloading {slot.name})" if slot.name else "") + "..."):
                slot.load(model_name)
        with st.spinner("Thinking..."):
            t0 = time.perf_counter()
            options = {'automatic_reference': True} if automatic_reference else {}
            ans = slot.answer(model_name, media, prior.strip(), question.strip(), depth_info.strip(), **options)
            finished = time.perf_counter()
            seconds = finished - started
        st.session_state["result"] = {"sig": signature, "answer": ans, "seconds": seconds, "error": None,
                                     "timings": dict(model_loading=t0-started, answer_execution=finished-t0,
                                                     total=seconds)}
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        if is_out_of_memory(exc):
            error = ("Out of GPU memory. The app is capped at the GPU's dedicated VRAM so it fails here "
                     "instead of spilling into system RAM and slowing down 10-50x. Close other programs "
                     "using the GPU, or use a smaller / quantized config (e.g. `quantization: 8bit`).\n\n"
                     + error)
        st.session_state["result"] = {"sig": signature, "answer": None, "seconds": None,
                                      "error": error, "tb": traceback.format_exc()}
    st.rerun()  # refresh the sidebar's loaded-model / GPU memory line
if not ready:
    st.caption("Provide a video/picture and a question to enable Answer.")

result = st.session_state.get("result")
if result and result["sig"] == signature:
    if result["error"]:
        st.error(result["error"])
        with st.expander("Traceback"):
            st.code(result["tb"])
    else:
        ans = result["answer"]
        cols = st.columns(4)
        fallback = ans.evidence is not None and ans.evidence.get("used_fallback", False)
        assumed_reference = bool((ans.evidence or {}).get('automatic_reference', {}).get('selected'))
        label = 'Measurement unavailable' if fallback else ('Estimated answer' if assumed_reference else 'Model answer')
        cols[0].metric(label,
                       "—" if fallback else f"{fmt(ans.value)} {ans.unit or ''}".strip())
        cols[1].metric("Latency", f"{result['seconds']:.2f} s")
        if result.get('timings'):
            cols[1].caption('Includes model loading and answer execution; excludes page rendering.')
            with st.expander('Where the time went'):
                st.json(result['timings'])
                if ans.extra.get('Timing (seconds)'):
                    st.json(ans.extra['Timing (seconds)'])
                if 'Preparation cache hit' in ans.extra:
                    st.caption('Prepared frames: '+('reused' if ans.extra['Preparation cache hit'] else 'fresh / cache bypass'))
        if ground_truth is not None:
            score, rel, score_reason = dataset.score_answer(ans, ground_truth, ground_truth_unit)
            cols[2].metric("Ground truth", f"{fmt(ground_truth)} {ground_truth_unit or '(unit unknown)'}")
            cols[3].metric("MRA", fmt(score))
            cols[3].caption("Mean Relative Accuracy (0–1): higher is better. Averaged across 10 relative-error thresholds.")
            if score_reason:
                cols[3].caption(score_reason)
            else:
                cols[3].caption(f"Relative error: {rel:.1%} · compared in {ground_truth_unit}")
        if not ans.ok:
            st.warning("The model's reply had no number in it.")
        render_evidence(media, ans)
        if model_name.startswith('qp:'):
            render_independent_check(media,prior,question,depth_info,ans,signature)
        # Open only when it is the sole explanation; measured answers already show boxes and steps above.
        with st.expander("Diagnostic model output" if fallback else "Model output", expanded=ans.evidence is None):
            st.code(ans.raw_text or "(empty)", language=None)
        if ans.extra:
            with st.expander("Details (prompt, frames, ...)"):
                for key, value in ans.extra.items():
                    st.markdown(f"**{key}**")
                    st.code(str(value), language=None)
