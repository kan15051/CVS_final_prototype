import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from prototype.media import MediaInput
from prototype.models import build_model


class AutomaticReferenceTest(unittest.TestCase):
    def answer(self, candidates, prior='', automatic=True, question='What is the length of the bus in m?'):
        def detected(media, queries):
            boxes = np.zeros((1, len(queries), 2, 4))
            scores = np.zeros(boxes.shape[:-1])
            for q, name in enumerate(queries):
                for k, (box, score) in enumerate(candidates.get(name, [])):
                    boxes[0, q, k], scores[0, q, k] = box, score
            return 'controlled fixture', dict(queries=queries, width=400, height=240), dict(
                frame_idx=np.array([0]), boxes=boxes, scores=scores)
        with patch('prototype.models.frame_geometry.detections.load_detections', side_effect=detected) as load:
            result = build_model('Frame geometry').answer(MediaInput('image', Path('fixture.png')),
                prior, question, automatic_reference=automatic)
        return result, load.call_count

    def test_automatic_person_is_explicit_assumption_and_uses_one_detection_pass(self):
        answer, calls = self.answer({'bus': [([10, 20, 210, 80], .9)],
                                    'person': [([280, 20, 320, 220], .9)]})
        self.assertAlmostEqual(answer.value, 1.7)
        self.assertFalse(answer.evidence['used_fallback'])
        self.assertEqual(answer.evidence['calibration_status'], 'assumed_reference_size')
        self.assertEqual(answer.evidence['automatic_reference']['selected']['assumed_size_m'], 1.7)
        self.assertEqual(calls, 1)

    def test_clipped_seated_and_ambiguous_people_are_rejected(self):
        for boxes in [[([380, 20, 400, 220], .9)], [([280, 80, 350, 150], .9)],
                      [([230, 20, 260, 220], .9), ([320, 20, 350, 220], .85)]]:
            with self.subTest(boxes=boxes):
                answer, _ = self.answer({'bus': [([10, 20, 210, 80], .9)], 'person': boxes})
                self.assertTrue(answer.evidence['used_fallback'])
                self.assertIsNone(answer.evidence['automatic_reference']['selected'])

    def test_same_box_cannot_be_target_and_automatic_reference(self):
        answer, _ = self.answer({'bus': [([280, 20, 320, 220], .9)],
                                'person': [([280, 20, 320, 220], .85)]})
        self.assertTrue(answer.evidence['used_fallback'])

    def test_explicit_prior_wins_over_automatic_mode(self):
        answer, _ = self.answer({'bus': [([10, 20, 210, 80], .9)],
                                'ruler': [([250, 180, 350, 190], .9)]}, prior='length of ruler = 1 m')
        self.assertAlmostEqual(answer.value, 2)
        self.assertNotIn('automatic_reference', answer.evidence)

    def test_disabled_or_missing_reference_never_silently_assigns_scale(self):
        for automatic in [False, True]:
            answer, _ = self.answer({'bus': [([10, 20, 210, 80], .9)]}, automatic=automatic)
            self.assertTrue(answer.evidence['used_fallback'])

    def test_conflicting_catalog_scales_are_unavailable(self):
        answer, _ = self.answer({'bus': [([10, 20, 210, 80], .9)],
                                'person': [([280, 20, 320, 220], .9)],
                                'tennis ball': [([220, 100, 240, 120], .9)]})
        self.assertTrue(answer.evidence['used_fallback'])
        self.assertEqual(answer.evidence['automatic_reference']['reason'], 'candidate_scales_disagree')

    def test_ball_reference_uses_diameter_and_is_labeled_as_assumed(self):
        answer, _ = self.answer({'bus': [([10, 20, 210, 80], .9)],
                                'tennis ball': [([220, 100, 240, 120], .9)]})
        self.assertAlmostEqual(answer.value, .67)
        self.assertEqual(answer.evidence['automatic_reference']['selected']['query'], 'tennis ball')

    def test_reference_cannot_overlap_second_instance_of_paired_target(self):
        answer, _ = self.answer({'boat': [([10, 20, 50, 220], .95), ([280, 20, 320, 220], .8)],
                                'person': [([280, 20, 320, 220], .75)]},
                               question='What is the distance between the two boats in m?')
        self.assertTrue(answer.evidence['used_fallback'])
