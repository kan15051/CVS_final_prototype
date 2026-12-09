import unittest

from prototype.evidence import measurement_summary
from test_evidence import evidence_fixture


class ResultExplanationTest(unittest.TestCase):
    def test_2d_explanation_does_not_claim_estimated_depth(self):
        evidence = evidence_fixture()
        text = measurement_summary(evidence, 'm')
        self.assertIn('400', text)
        self.assertIn('same depth', text)
        self.assertIn('not inferred', text)

    def test_automatic_size_and_limitation_are_visible(self):
        evidence = evidence_fixture()
        evidence['automatic_reference'] = dict(selected=dict(query='person', assumed_size_m=1.7,
            limitation='Actual height is unknown.'))
        text = measurement_summary(evidence, 'cm')
        self.assertIn('assumed', text.lower())
        self.assertIn('1.7 m', text)
        self.assertIn('Actual height is unknown.', text)

    def test_depth_calibration_is_distinct_from_inferred_depth_map(self):
        evidence = evidence_fixture()
        evidence['method'] = '3d'
        evidence['depth_inputs'] = [{'value': 10}]
        text = measurement_summary(evidence, 'cm')
        self.assertIn('supplied', text)
        self.assertIn('no depth map was inferred', text)

    def test_unavailable_result_does_not_explain_a_fallback_as_measured(self):
        evidence = evidence_fixture()
        evidence.update(used_fallback=True, reason='automatic_reference_unavailable')
        text = measurement_summary(evidence, 'cm')
        self.assertIn('unavailable', text.lower())
        self.assertNotIn('400', text)

    def test_explanation_includes_actual_pixel_equation_and_observation_interval(self):
        evidence = evidence_fixture()
        evidence['tracks'][0]['observations'].append(dict(frame_index=40,time_s=2.0,
            box=[20,10,60,20],score=.9,used=True))
        text = measurement_summary(evidence, 'cm')
        self.assertIn('40 px',text)
        self.assertIn('0.1 m/px',text)
        self.assertIn('0–2 s',text)
