"""Render recorded measurements; never infer or invent detection boxes."""
from PIL import Image, ImageDraw, ImageFont

from .models.frame_geometry.parse import KIND_DIM

TARGET_COLOR = (0, 91, 170)
REFERENCE_COLOR = (142, 62, 0)
EXCLUDED_COLOR = (90, 90, 90)
SI_UNITS = {"L": "m", "V": "m/s", "A": "m/s^2"}
PIXEL_UNITS = {"L": "px", "V": "px/s", "A": "px/s^2"}


def evidence_frames(evidence, retained_only=False):
    """Sorted observed source frame indices, optionally retained target frames only."""
    return sorted({
        obs["frame_index"] for track in evidence.get("tracks", [])
        if not retained_only or track["role"] == "target"
        for obs in track["observations"] if not retained_only or obs["used"]
    })


def frame_observations(evidence, frame_index):
    return [dict(obs, role=track["role"], query=track["query"], instance=track["instance"])
            for track in evidence.get("tracks", []) for obs in track["observations"]
            if obs["frame_index"] == frame_index]


def _source_frame(media, frame_index):
    if frame_index < 0:
        raise ValueError("Invalid negative frame index.")
    if media.kind == "image":
        if frame_index != 0:
            raise ValueError("A still image has only frame 0.")
        with Image.open(media.path) as image:
            return image.convert("RGB")
    import av

    with av.open(str(media.path)) as container:
        for index, frame in enumerate(container.decode(video=0)):
            if index == frame_index:
                return frame.to_image().convert("RGB")
    raise ValueError(f"Source frame {frame_index} could not be decoded; no substitute was used.")


def render_frame_pair(media, evidence, frame_index):
    """Return untouched/annotated copies of the exact same source observation."""
    original = _source_frame(media, frame_index)
    original.thumbnail((1280, 1280))
    annotated = original.copy()
    width, height = original.size
    detector_width, detector_height = evidence["detector_size"]
    if detector_width <= 0 or detector_height <= 0:
        raise ValueError("Detector dimensions are missing; boxes cannot be mapped to the source.")
    sx, sy = width / detector_width, height / detector_height
    draw = ImageDraw.Draw(annotated)
    font = ImageFont.load_default(size=max(10, min(16, width // 45)))
    for obs in frame_observations(evidence, frame_index):
        box = obs["box"]
        x1, y1, x2, y2 = box[0] * sx, box[1] * sy, box[2] * sx, box[3] * sy
        x1, x2 = max(0, min(width - 1, x1)), max(0, min(width - 1, x2))
        y1, y2 = max(0, min(height - 1, y1)), max(0, min(height - 1, y2))
        if x2 <= x1 or y2 <= y1:
            continue
        color = TARGET_COLOR if obs["role"] == "target" else REFERENCE_COLOR
        if not obs["used"]:
            color = EXCLUDED_COLOR
        draw.rectangle((x1, y1, x2, y2), outline=color, width=3)
        status = " | excluded" if not obs["used"] else ""
        label = (f"{obs['role'].title()}: {obs['query']} #{obs['instance']}{status}\n"
                 f"{box[2] - box[0]:.1f} x {box[3] - box[1]:.1f} px | score {obs['score']:.2f}")
        bounds = draw.multiline_textbbox((0, 0), label, font=font)
        tw, th = bounds[2] + 8, bounds[3] + 8
        tx = max(0, min(x1, width - tw))
        ty = max(0, y1 - th) if y1 >= th else min(y2 + 2, max(0, height - th))
        draw.rectangle((tx, ty, min(width, tx + tw), min(height, ty + th)), fill=color)
        draw.multiline_text((tx + 4, ty + 2), label, font=font, fill="white")
    return original, annotated


def measurement_summary(evidence, unit):
    """Short factual explanation of this computation, never a generated rationale."""
    e = evidence
    if e['used_fallback']:
        return f"Measurement unavailable: {e.get('reason', 'insufficient evidence')}. No measured answer is available."
    sentences = [f"Result: {e['prediction']:.4g} {unit or ''}."]
    automatic = e.get('automatic_reference', {}).get('selected')
    if automatic:
        sentences.append(f"Scale uses an assumed {automatic['query']} size of {automatic['assumed_size_m']:g} m. "
                         + automatic['limitation'])
    if e['method'] == 'depth_info':
        sentences.append('This value comes directly from supplied depth; it was not measured from image boxes.')
    elif e['method'] == '2d_scale':
        scale = e.get('scale_2d_m_per_px')
        if scale is not None:
            pixel_quantity = e.get('target_px_quantity')
            if pixel_quantity is not None:
                dimension = KIND_DIM.get(e['question_spec']['kind'], 'L')
                sentences.append(f"Recorded calculation: {pixel_quantity:.4g} {PIXEL_UNITS[dimension]} × "
                                 f"{scale:.4g} m/px = {e['value_si']:.4g} {SI_UNITS[dimension]}.")
            else:
                sentences.append(f"Selected reference tracks give {scale:.4g} m/px.")
        sentences.append('Depth is not inferred: target and reference are assumed to be at the same depth with the measured extent parallel to the image plane.')
    else:
        sentences.append('3D geometry uses supplied object depths and the recorded camera calibration; no depth map was inferred.')
        if e.get('focal_source') == 'default':
            sentences.append('Focal length is assumed.')
    if e.get('temporal_support'):
        sentences.append('Motion calibration uses the shared supported time interval shown below.')
    target_times = [obs['time_s'] for track in e.get('tracks', []) if track['role'] == 'target'
                    for obs in track['observations'] if obs.get('used', True)]
    if target_times and max(target_times) > min(target_times):
        sentences.append(f"Retained target observations span {min(target_times):g}–{max(target_times):g} s; "
                         "requested times and fit details are shown below.")
    return ' '.join(sentences)


def calculation_steps(evidence, unit):
    """Explain the stored computation, including assumptions and non-measurements."""
    e = evidence
    if e["used_fallback"]:
        return [f"Measurement unavailable: {e['reason']}.",
                f"Fallback source: {e.get('fallback_kind', 'unknown')}. "
                "A diagnostic fallback value is kept in the technical record; no measured answer is available."]
    kind = e["question_spec"]["kind"]
    dimension = KIND_DIM.get(kind, "L")
    si_unit, px_unit = SI_UNITS[dimension], PIXEL_UNITS[dimension]
    steps = []
    method = e["method"]
    if method == "depth_info":
        steps.append("Source: supplied depth information; no bounding-box measurement was used.")
    elif method in {"2d_scale", "2d_scale_in_3d", "3d_scene_depth"}:
        scale = e.get("scale_used_m_per_px") if method != "2d_scale" else e.get("scale_2d_m_per_px")
        if method == "3d_scene_depth":
            focal_source = "assumed" if e.get("focal_source") == "default" else "calibrated from prior and depth"
            steps.append(f"Focal length: {e['focal_px']:.6g} px ({focal_source}).")
            steps.append(f"Assumed scene depth: {e['scene_median_depth']:.6g} m. "
                         f"Scale = depth / focal length = {scale:.6g} m/px.")
        else:
            references = [t for t in e.get("tracks", []) if t["role"] == "reference"]
            if references:
                for ref in references:
                    dim = KIND_DIM.get(ref.get("kind"), "L")
                    steps.append(f"Reference {ref['query']}: {ref['known_si']:.6g} {SI_UNITS[dim]} / "
                                 f"{ref['measurement_px']:.6g} {PIXEL_UNITS[dim]} = "
                                 f"{ref['scale_m_per_px']:.6g} m/px.")
            else:
                for ref in e.get("prior_tracks", []):
                    if "px_quantity" in ref:
                        steps.append(f"Reference: {ref['si']:.6g} m / {ref['px_quantity']:.6g} px = "
                                     f"{ref['scale_m_per_px']:.6g} m/px.")
            steps.append(f"Calibration uses the median of the valid reference scales: {scale:.6g} m/px.")
            if method == "2d_scale_in_3d":
                steps.append("Target depth is unavailable; this answer uses the size prior's 2D scale.")
        steps.append(f"Target {kind}: {e['target_px_quantity']:.6g} {px_unit} "
                     f"x {scale:.6g} m/px = {e['value_si']:.6g} {si_unit}.")
    else:
        focal = e.get("focal_px")
        if focal is not None:
            source = "assumed" if e.get("focal_source") == "default" else "calibrated from prior and depth"
            steps.append(f"Focal length: {focal:.6g} px ({source}).")
        steps.append("For each box center: u = (x - width/2)/f, v = (y - height/2)/f; "
                     "Z = depth / sqrt(1 + u^2 + v^2), X = u x Z, Y = v x Z. "
                     "Depth is distance from the camera, not the Z coordinate.")
        steps.append("Depth is bound to the selected object instance. Timed anchors are interpolated only "
                     "within their support. One timed anchor is a labeled constant-depth assumption; "
                     "no apparent-size depth or extrapolation is silently used. "
                     "Projected object sizes use box extent x axial Z / focal length.")
        steps.append(f"Target {kind} measured in 3D: {e['target_metric_quantity']:.6g} {si_unit}.")
    if kind == "size" and method != "depth_info":
        size_rule = {"height": "height", "width": "width", "length": "max(width, height)",
                     "thickness": "min(width, height)", "radius": "sqrt(width x height) / 2"}
        rule = size_rule.get(e["question_spec"].get("dim"), "sqrt(width x height)")
        steps.append(f"Per-frame pixel extent = {rule}, using the selected bounding box.")
        steps.append("Size is the median across the selected track, not necessarily the size of one displayed box.")
    elif kind == "orbit":
        steps.append("Orbital extent uses the larger of the X and Y position ranges over the full selected track. "
                     "A radius answer divides this extent by two; a diameter uses the extent directly. "
                     "This method does not restrict the track to requested time bounds.")
    elif kind in {"speed", "accel", "path", "displacement"}:
        steps.append("Motion uses box-center positions and the question's time interval. "
                     "Speed is a local quadratic derivative (averaged over the interval for average speed). "
                     "Acceleration is a quadratic second derivative; path sums distances between fitted positions.")
    elif kind == "distance":
        steps.append("Distance uses Euclidean separation between fitted box centers at the requested time, "
                     "or its median over shared observation times when no time was requested.")
    steps.append(f"Unit conversion: {e['value_si']:.6g} {si_unit} = {e['prediction']:.6g} {unit or si_unit}.")
    if e.get("flags"):
        steps.append("Measurement flags: " + ", ".join(e["flags"]) + ".")
    return steps
