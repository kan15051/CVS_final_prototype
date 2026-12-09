"""QuantiPhy validation split: questions, local videos and the MRA score."""
import math

from ._paths import QUANTIPHY_ROOT

VALIDATION_VIDEO_DIR = QUANTIPHY_ROOT / "data" / "validation"
MRA_THRESHOLDS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]  # as in QuantiPhy/evaluator.py


def load_validation():
    """One row per validation question: id, video_id, ..., question, prior, depth_info,
    ground_truth_posterior (see qp.data.load_questions)."""
    from qp.data import load_questions

    return load_questions("validation")


def local_validation_videos():
    """{video_id: path} for validation videos already on disk (names can have stray spaces)."""
    return {p.stem.strip(): p for p in VALIDATION_VIDEO_DIR.rglob("*.mp4")}


def download_validation_videos():
    from qp.data import ensure_videos

    return ensure_videos("validation")


def mra(pred, gt):
    """Mean relative accuracy for one question, same formula as QuantiPhy/evaluator.py."""
    if pred is None or gt is None or math.isnan(pred) or math.isnan(gt) or gt == 0:
        return math.nan
    rel_err = abs(abs(pred) - gt) / gt  # the evaluator scores abs() of parsed values
    return sum(rel_err < 1 - theta for theta in MRA_THRESHOLDS) / len(MRA_THRESHOLDS)


def score_answer(answer, ground_truth, ground_truth_unit):
    """Return (MRA, relative error, unavailable reason), comparing in the GT unit."""
    from .models.frame_geometry.parse import unit_to_si

    unavailable = (math.nan, math.nan)
    if (answer.value is None or not math.isfinite(answer.value)
            or (answer.evidence or {}).get('used_fallback', False)):
        return (*unavailable, 'MRA unavailable: no valid model measurement.')
    if ground_truth is None or not math.isfinite(ground_truth) or ground_truth <= 0:
        return (*unavailable, 'MRA unavailable: ground truth must be finite and positive.')
    for dimension in ('L', 'V', 'A'):
        gt_factor, gt_known = unit_to_si(ground_truth_unit, dimension)
        answer_factor, answer_known = unit_to_si(answer.unit, dimension)
        if gt_known and answer_known:
            converted = answer.value * answer_factor / gt_factor
            relative_error = abs(abs(converted) - ground_truth) / ground_truth
            return mra(converted, ground_truth), relative_error, None
    return (*unavailable, 'MRA unavailable: units are missing, unsupported or incompatible.')
