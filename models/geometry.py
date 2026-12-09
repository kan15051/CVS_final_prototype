"""Question-scoped object detection followed by geometric measurement."""

import math
import re
from time import perf_counter
from types import SimpleNamespace

from . import Answer, PhysicsQAModel, register

NAME = "Frame geometry"
REFERENCE = {"L": 0.94, "V": 1.25, "A": 4.0}
SI_UNIT = {"L": "m", "V": "m/s", "A": "m/s^2"}
TARGET_UNIT = re.compile(
    r"\bin\s*(meters?|metres?|centimeters?|millimeters?|kilometers?|km/h|"
    r"[cmk]?m\s*/\s*s\s*(?:\^\s*2|²|2)?|[cmk]?m)\b", re.IGNORECASE,
)


@register(NAME)
class FrameGeometry(PhysicsQAModel):
    """Measure objects from video frames using cached or remote detections."""

    def answer(self, media, prior, question, depth_info="", *, automatic_reference=False):
        started = perf_counter()
        from .frame_geometry.detections import load_detections
        from .frame_geometry.parse import KIND_DIM, parse_depth, parse_prior, parse_question
        from .frame_geometry.solver import VideoContext, solve
        from .frame_geometry.automatic import CATALOG, select_reference

        target, priors, depth = parse_question(question), parse_prior(prior), parse_depth(depth_info)
        if depth_info.strip() and not depth:
            raise ValueError('Could not parse depth information. Use e.g. distance_boat = 10 m, one object per line.')
        dimension = KIND_DIM.get(target.get("kind"), "L")
        requested = TARGET_UNIT.findall(question)
        unit = re.sub(r"\s+", "", requested[-1]).lower().replace("²", "^2") if requested else SI_UNIT[dimension]

        targets = target.get("objects", [])
        references = [obj for spec in priors for obj in spec.get("objects", [])]
        queries = list(dict.fromkeys(obj["query"] for obj in targets + references if obj["query"]))
        use_automatic = automatic_reference and not prior.strip() and target.get('ok')
        if use_automatic:
            queries = list(dict.fromkeys(queries + [item['query'] for item in CATALOG]))
        fps = 1.0 if media.kind == "image" else media.fps
        if fps is None or not math.isfinite(fps) or fps <= 0:
            raise ValueError("Provide a positive frame rate for video measurement.")
        parsed = perf_counter()
        if target.get("ok") and priors and target["kind"] == "camera_dist":
            source, meta, detections = "supplied depth", {}, None
        elif target.get("ok") and (priors or use_automatic) and queries:
            source, meta, detections = load_detections(media, queries)
        else:
            source, meta, detections = "none", {}, None
        detected = perf_counter()

        row = SimpleNamespace(qid=0, target_unit=unit, category="3D" if depth else "2D")
        context = VideoContext(meta, detections, fps)
        automatic = None
        if use_automatic:
            priors, automatic = select_reference(context, targets,
                paired_target=target['kind'] == 'distance' and len(targets) == 1)
        selected = perf_counter()
        result = solve(row, target, priors, depth, context, targets, REFERENCE, filter_visibility=True)
        solved = perf_counter()
        result['timing_seconds'] = dict(parsing=parsed-started, detection_acquisition=detected-parsed,
            reference_selection=selected-detected, solving=solved-selected, total=solved-started)
        if automatic is not None:
            result['automatic_reference'] = automatic
            if automatic['selected'] is None and result['reason'] == 'prior_parse_failed':
                result['reason'] = 'automatic_reference_unavailable'
            if not result['used_fallback']:
                result['geometric_calibration_status'] = result['calibration_status']
                result['calibration_status'] = 'assumed_reference_size'
                result['assumptions'].append('automatic_reference_size_is_assumed')
                result['flags'].append('assumed_reference_size')
        value = float(result["prediction"])
        if result["used_fallback"]:
            message = f"{value:.6g} {unit} (fallback, {result['reason']})"
        else:
            message = f"{value:.6g} {unit} ({result['method']})"
        details = {
            "Timing (seconds)": result['timing_seconds'],
            "Detection source": source,
            "Object queries": queries,
            "Sampled frames": len(detections["frame_idx"]) if detections is not None else 0,
            "Method": result["method"],
            "Visibility filter": result.get("visibility_filter", "Not applicable"),
            "Target measurement in pixels": result.get("target_px_quantity"),
            "Scale in metres per pixel": result.get("scale_2d_m_per_px"),
            "Prior tracks": result.get("prior_tracks", []),
            "Target tracks": result.get("target_tracks", []),
            "Flags": result["flags"],
        }
        result["detection_source"] = source
        return Answer(value=value, unit=unit, raw_text=message, extra=details, evidence=result)
