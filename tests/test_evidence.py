"""Check evidence against literal image coordinates and geometric quantities."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from prototype.media import MediaInput
from prototype.models import build_model


def evidence_fixture():
    return {
        "tracks": [{"role": "target", "query": "boat", "instance": 1,
                    "observations": [{"frame_index": 0, "time_s": 0.0,
                                      "box": [10, 10, 50, 20], "score": 0.9, "used": True}]}],
        "detector_size": [200, 120], "fps": 20, "used_fallback": False,
        "method": "2d_scale", "question_spec": {"kind": "size", "dim": "length", "times": {}},
        "prior_tracks": [{"px_quantity": 30, "si": 3, "scale_m_per_px": 0.1}],
        "scale_2d_m_per_px": 0.1, "target_px_quantity": 40,
        "value_si": 4, "prediction": 400, "flags": [],
    }


class EvidenceTest(unittest.TestCase):
    def test_overlay_uses_detector_scale_and_preserves_original(self):
        from prototype.evidence import render_frame_pair
        with TemporaryDirectory() as directory:
            path = Path(directory) / "scene.png"
            Image.new("RGB", (400, 240), "white").save(path)
            original, annotated = render_frame_pair(MediaInput("image", path), evidence_fixture(), 0)
            self.assertEqual(original.size, (400, 240))
            self.assertEqual(original.getpixel((20, 40)), (255, 255, 255))
            self.assertNotEqual(annotated.getpixel((20, 40)), (255, 255, 255))
            self.assertEqual(annotated.getpixel((300, 200)), (255, 255, 255))

    def test_no_substitution_for_missing_observation(self):
        from prototype.evidence import frame_observations
        self.assertEqual(frame_observations(evidence_fixture(), 1), [])
        self.assertEqual(len(frame_observations(evidence_fixture(), 0)), 1)

    def test_calculation_includes_actual_scale_and_requested_unit(self):
        from prototype.evidence import calculation_steps
        text = "\n".join(calculation_steps(evidence_fixture(), "cm"))
        self.assertIn("3 m / 30 px = 0.1 m/px", text)
        self.assertIn("40 px", text)
        self.assertIn("4 m = 400 cm", text)

    def test_fallback_does_not_claim_pixel_measurement(self):
        from prototype.evidence import calculation_steps
        data = dict(evidence_fixture(), used_fallback=True, reason="target_not_detected",
                    fallback_kind="reference_constant")
        text = "\n".join(calculation_steps(data, "cm"))
        self.assertIn("target_not_detected", text)
        self.assertNotIn("40 px", text)

    def test_motion_frames_and_units_use_retained_track(self):
        from prototype.evidence import calculation_steps, evidence_frames
        data = evidence_fixture()
        data["question_spec"]["kind"] = "speed"
        data["tracks"][0]["observations"] = [
            {"frame_index": i, "time_s": i / 20, "box": [i, 10, i + 20, 20],
             "score": 0.9, "used": i >= 2} for i in range(6)
        ]
        self.assertEqual(evidence_frames(data, retained_only=True), [2, 3, 4, 5])
        self.assertIn("px/s", "\n".join(calculation_steps(data, "m/s")))

    def test_unknown_models_have_no_invented_evidence(self):
        answer = build_model("stub").answer(MediaInput("image", Path("unused")), "3 m", "Length?")
        self.assertIsNone(answer.evidence)

    def test_scene_depth_calculation_discloses_assumed_focal_length(self):
        from prototype.evidence import calculation_steps
        data = dict(evidence_fixture(), method="3d_scene_depth", scene_median_depth=10,
                    focal_px=160, focal_source="default", scale_used_m_per_px=0.0625,
                    value_si=2.5, prediction=250)
        text = "\n".join(calculation_steps(data, "cm"))
        self.assertIn("160 px (assumed)", text)
        self.assertIn("10 m", text)

    def test_orbit_explanation_matches_full_track_extent_not_derivatives(self):
        from prototype.evidence import calculation_steps
        data = evidence_fixture()
        data["question_spec"].update(kind="orbit", dim="radius", times={"t1": 1, "t2": 2})
        text = "\n".join(calculation_steps(data, "cm"))
        self.assertIn("full selected track", text)
        self.assertIn("radius", text)
        self.assertNotIn("quadratic", text)

    def test_video_decodes_exact_index_and_rejects_past_end(self):
        import av
        from prototype.evidence import render_frame_pair
        with TemporaryDirectory() as directory:
            path = Path(directory) / "scene.mp4"
            with av.open(str(path), "w") as container:
                stream = container.add_stream("mpeg4", rate=20)
                stream.width, stream.height, stream.pix_fmt = 200, 120, "yuv420p"
                for brightness in (40, 100, 200):
                    frame = av.VideoFrame.from_ndarray(np.full((120, 200, 3), brightness, np.uint8), format="rgb24")
                    for packet in stream.encode(frame):
                        container.mux(packet)
                for packet in stream.encode():
                    container.mux(packet)
            data = evidence_fixture()
            data["tracks"][0]["observations"][0].update(frame_index=2, time_s=0.1)
            before, _ = render_frame_pair(MediaInput("video", path, 20), data, 2)
            self.assertGreater(np.asarray(before).mean(), 180)
            with self.assertRaisesRegex(ValueError, "frame"):
                render_frame_pair(MediaInput("video", path, 20), data, 3)


if __name__ == "__main__":
    unittest.main()
