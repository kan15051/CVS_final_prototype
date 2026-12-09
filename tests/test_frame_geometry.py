"""Model-free integration checks using labeled synthetic detection tracks."""

import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from prototype.media import MediaInput
from prototype.models import available_models, build_model
from prototype.models.frame_geometry.detections import cache_path, pack_detections
from prototype.models.geometry import NAME
from prototype.models.frame_geometry.solver import solve


class FrameGeometryTest(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.media_path = self.root / "scene.mp4"
        self.media_path.write_bytes(b"synthetic media key")
        self.media = MediaInput("video", self.media_path, 20.0)
        self.prior = "length of ruler = 3 m"
        self.model = build_model(NAME)
        env = patch.dict(os.environ, {"FRAME_GEOMETRY_CACHE": str(self.root), "FRAME_GEOMETRY_URL": ""})
        env.start()
        self.addCleanup(env.stop)

    def save_tracks(self, queries, *tracks):
        boxes = np.stack(tracks, axis=1)[:, :, None, :].astype(np.float32)
        artifact = pack_detections(
            {"queries": queries, "width": 200, "height": 120},
            {"boxes": boxes, "scores": np.full(boxes.shape[:-1], 0.9), "frame_idx": np.arange(len(boxes))},
        )
        path = cache_path(self.media_path, queries)
        path.write_bytes(artifact)
        return path

    def moving_scene(self):
        positions = -18 + np.arange(60)
        boat = np.column_stack([np.maximum(0, positions), np.full(60, 40), positions + 40, np.full(60, 60)])
        ruler = np.tile([130, 80, 160, 90], (60, 1))
        self.save_tracks(["boat", "ruler"], boat, ruler)

    def test_cached_size_and_registry_need_no_detector(self):
        self.save_tracks(["boat", "ruler"], [[10, 10, 50, 20]], [[130, 80, 160, 90]])
        still = MediaInput("image", self.media_path)
        result = self.model.answer(still, self.prior, "What is the length of the boat in cm?")
        self.assertAlmostEqual(result.value, 400)
        self.assertEqual(result.unit, "cm")
        self.assertEqual(result.extra["Detection source"], "cache")
        self.assertIn("stub", available_models())
        self.assertNotIn("torch", sys.modules)
        self.assertNotIn("transformers", sys.modules)

    def test_clipping_filter_reaches_the_numeric_answer(self):
        self.moving_scene()
        result = self.model.answer(self.media, self.prior, "What is the average speed of the boat in m/s?")
        with patch("prototype.models.frame_geometry.solver.solve",
                   side_effect=lambda *args, **kwargs: solve(*args, filter_visibility=False)):
            baseline = self.model.answer(self.media, self.prior, "What is the average speed of the boat in m/s?")
        self.assertLess(abs(result.value - 2.0), abs(baseline.value - 2.0))
        self.assertAlmostEqual(result.value, 2.0, delta=0.15)
        self.assertEqual(result.extra["Visibility filter"]["reason"], "applied")
        self.assertEqual(result.extra["Prior tracks"][0]["n_frames"], 60)

    def test_requested_interval_survives_filter(self):
        self.moving_scene()
        result = self.model.answer(
            self.media, self.prior, "What is the average speed of the boat between 0 s and 2 s in m/s?",
        )
        self.assertEqual(result.extra["Visibility filter"]["reason"], "would_drop_requested_time")
        self.assertLess(result.value, 2.0)

    def test_still_distance(self):
        self.save_tracks(
            ["boat", "pier", "ruler"], [[10, 10, 30, 30]], [[50, 10, 70, 30]], [[130, 80, 160, 90]],
        )
        still = MediaInput("image", self.media_path)
        result = self.model.answer(still, self.prior, "What is the distance between the boat and the pier in m?")
        self.assertAlmostEqual(result.value, 4.0)

    def test_camera_distance_comes_from_supplied_depth(self):
        result = self.model.answer(
            self.media, self.prior, "What is the distance of the boat from the camera in m?", "distance_boat = 11.8 m",
        )
        self.assertAlmostEqual(result.value, 11.8)
        self.assertEqual(result.extra["Detection source"], "supplied depth")

    def test_unreadable_depth_is_not_silently_treated_as_no_depth(self):
        with self.assertRaisesRegex(ValueError,'depth'):
            self.model.answer(self.media,self.prior,'What is the length of the boat in m?',
                              'boat is probably near the camera')

    def test_acceleration_and_its_output_unit(self):
        t = np.arange(60) / 20
        x = 45 + 5 * t**2
        boat = np.column_stack([x, np.full(60, 40), x + 20, np.full(60, 60)])
        ruler = np.tile([130, 80, 160, 90], (60, 1))
        self.save_tracks(["boat", "ruler"], boat, ruler)
        result = self.model.answer(self.media, self.prior, "What is the acceleration of the boat in cm/s²?")
        self.assertAlmostEqual(result.value, 100, places=4)
        self.assertEqual(result.unit, "cm/s^2")

    def test_cache_miss_with_no_worker_explains_what_is_needed(self):
        with self.assertRaisesRegex(ValueError, "No cached detections"):
            self.model.answer(self.media, self.prior, "What is the average speed of the boat in m/s?")

    def test_evidence_reproduces_pixel_calculation_and_selected_boxes(self):
        self.save_tracks(["boat", "ruler"], [[10, 10, 50, 20]], [[130, 80, 160, 90]])
        answer = self.model.answer(MediaInput("image", self.media_path), self.prior,
                                   "What is the length of the boat in cm?")
        evidence = getattr(answer, "evidence", None)
        self.assertIsNotNone(evidence, "Answers must expose the actual solver evidence")
        self.assertEqual(evidence["target_px_quantity"], 40)
        self.assertAlmostEqual(evidence["scale_2d_m_per_px"], 0.1)
        self.assertEqual(evidence["prediction"], 400)
        target, reference = evidence["tracks"]
        self.assertEqual(target["observations"][0]["box"], [10, 10, 50, 20])
        self.assertEqual(reference["observations"][0]["box"], [130, 80, 160, 90])
        self.assertEqual(target["observations"][0]["frame_index"], 0)
        self.assertEqual(reference["measurement_px"], 30)
        self.assertEqual(reference["known_si"], 3)

    def test_prior_without_equals_reaches_measured_answer_instead_of_fallback(self):
        self.save_tracks(["boat", "ruler"], [[10, 10, 50, 20]], [[130, 80, 160, 90]])
        answer = self.model.answer(MediaInput("image", self.media_path), "length of ruler 3 m",
                                   "What is the length of the boat in cm?")
        self.assertFalse(answer.evidence["used_fallback"])
        self.assertAlmostEqual(answer.value, 400)
        self.assertEqual(len(answer.evidence["tracks"]), 2)

    def test_evidence_marks_filtered_frames_without_filtering_reference(self):
        self.moving_scene()
        answer = self.model.answer(self.media, self.prior, "What is the average speed of the boat in m/s?")
        evidence = getattr(answer, "evidence", None)
        self.assertIsNotNone(evidence)
        target, reference = evidence["tracks"]
        self.assertFalse(target["observations"][0]["used"])
        self.assertTrue(target["observations"][-1]["used"])
        self.assertTrue(all(obs["used"] for obs in reference["observations"]))
        self.assertEqual(len(reference["observations"]), 60)
        self.assertEqual(target["observations"][-1]["frame_index"], 59)
        self.assertEqual(target["observations"][-1]["time_s"], 2.95)

    def test_fallback_and_supplied_depth_are_distinct_evidence_states(self):
        fallback = self.model.answer(self.media, "", "What is the length of the boat in m?")
        evidence = getattr(fallback, "evidence", None)
        self.assertIsNotNone(evidence)
        self.assertTrue(evidence["used_fallback"])
        self.assertEqual(evidence["reason"], "prior_parse_failed")
        self.assertEqual(evidence["tracks"], [])
        depth = self.model.answer(self.media, self.prior,
                                  "What is the distance of the boat from the camera in m?",
                                  "distance_boat = 11.8 m")
        self.assertFalse(depth.evidence["used_fallback"])
        self.assertEqual(depth.evidence["method"], "depth_info")
        self.assertEqual(depth.evidence["depth_inputs"][0]["d"], 11.8)

    def test_depth_assumptions_and_3d_positions_are_recorded(self):
        import json
        self.save_tracks(["boat", "ruler"], [[10, 10, 50, 20]], [[130, 80, 160, 90]])
        answer = self.model.answer(MediaInput("image", self.media_path), self.prior,
                                   "What is the length of the boat in m?", "distance_boat = 10 m")
        e = answer.evidence
        self.assertEqual(e["method"], "3d_default_focal")
        self.assertEqual(e["focal_source"], "default")
        self.assertEqual(e["focal_px"], 160)
        position = e["tracks"][0]["positions_3d_m"][0]
        self.assertAlmostEqual(sum(x * x for x in position), 100)
        json.dumps(e, allow_nan=False)

    def test_two_target_queries_keep_their_own_boxes(self):
        self.save_tracks(["boat", "pier", "ruler"], [[10, 10, 30, 30]],
                         [[50, 10, 70, 30]], [[130, 80, 160, 90]])
        answer = self.model.answer(MediaInput("image", self.media_path), self.prior,
                                   "What is the distance between the boat and the pier in m?")
        targets = [track for track in answer.evidence["tracks"] if track["role"] == "target"]
        self.assertEqual([t["query"] for t in targets], ["boat", "pier"])
        self.assertEqual([t["instance"] for t in targets], [1, 2])
        self.assertEqual(targets[1]["observations"][0]["box"], [50, 10, 70, 30])

    def test_multiple_references_record_each_scale_and_the_combined_median(self):
        self.save_tracks(["boat", "ruler", "marker"], [[10, 10, 50, 20]],
                         [[130, 80, 160, 90]], [[160, 80, 190, 90]])
        answer = self.model.answer(MediaInput("image", self.media_path),
                                   "length of ruler = 3 m; length of marker = 6 m",
                                   "What is the length of the boat in cm?")
        refs = [t for t in answer.evidence["tracks"] if t["role"] == "reference"]
        self.assertEqual([t["scale_m_per_px"] for t in refs], [0.1, 0.2])
        self.assertAlmostEqual(answer.evidence["scale_2d_m_per_px"], 0.15)
        self.assertAlmostEqual(answer.value, 600)

    def test_two_instances_of_one_query_preserve_separate_observations(self):
        boxes = np.array([[[[10, 10, 30, 30], [50, 10, 70, 30]],
                           [[130, 80, 160, 90], [0, 0, 0, 0]]]], np.float32)
        artifact = pack_detections({"queries": ["boat", "ruler"], "width": 200, "height": 120},
                                   {"boxes": boxes, "scores": np.array([[[0.9, 0.8], [0.9, 0]]]),
                                    "frame_idx": np.array([0])})
        cache_path(self.media_path, ["boat", "ruler"]).write_bytes(artifact)
        answer = self.model.answer(MediaInput("image", self.media_path), self.prior,
                                   "What is the distance between the two boats in m?")
        targets = [t for t in answer.evidence["tracks"] if t["role"] == "target"]
        self.assertEqual([t["instance"] for t in targets], [1, 2])
        self.assertEqual([t["observations"][0]["box"][0] for t in targets], [10, 50])
        self.assertAlmostEqual(answer.value, 4)


if __name__ == "__main__":
    unittest.main()
