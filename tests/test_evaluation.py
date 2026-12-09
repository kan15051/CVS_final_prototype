import math
import unittest

from prototype import dataset
from prototype.models import Answer


class EvaluationTest(unittest.TestCase):
    def test_converts_meters_to_ground_truth_centimeters(self):
        score, relative_error, reason = dataset.score_answer(Answer(.099, 'm'), 9.9, 'cm')
        self.assertEqual(score, 1)
        self.assertAlmostEqual(relative_error, 0)
        self.assertIsNone(reason)

    def test_preserves_threshold_scoring_after_speed_conversion(self):
        score, relative_error, _ = dataset.score_answer(Answer(36, 'km/h'), 20, 'm/s')
        self.assertEqual(score, .4)
        self.assertEqual(relative_error, .5)

    def test_word_units_are_supported(self):
        score, _, _ = dataset.score_answer(Answer(4.77, 'meters'), 477, 'centimeters')
        self.assertEqual(score, 1)

    def test_unknown_or_incompatible_units_do_not_produce_score(self):
        for answer_unit, gt_unit in [(None, 'cm'), ('m/s', 'm'), ('m', None), ('kg', 'kg')]:
            with self.subTest(answer_unit=answer_unit, gt_unit=gt_unit):
                score, relative_error, reason = dataset.score_answer(Answer(10, answer_unit), 10, gt_unit)
                self.assertTrue(math.isnan(score))
                self.assertTrue(math.isnan(relative_error))
                self.assertTrue(reason)

    def test_unavailable_measurement_cannot_receive_score(self):
        for answer in [Answer(None, 'cm'), Answer(math.inf, 'cm'),
                       Answer(10, 'cm', evidence={'used_fallback': True})]:
            score, _, reason = dataset.score_answer(answer, 10, 'cm')
            self.assertTrue(math.isnan(score))
            self.assertTrue(reason)

    def test_zero_ground_truth_is_explicitly_unscorable(self):
        score, _, reason = dataset.score_answer(Answer(0, 'cm'), 0, 'cm')
        self.assertTrue(math.isnan(score))
        self.assertTrue(reason)
