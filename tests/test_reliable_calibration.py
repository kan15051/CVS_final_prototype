"""Literal geometric fixtures: no detector, benchmark labels or model weights."""
from types import SimpleNamespace
import unittest

import numpy as np

from prototype.models.frame_geometry.parse import parse_prior, parse_question
from prototype.models.frame_geometry.solver import VideoContext, solve
from prototype.models.geometry import REFERENCE


def scene(queries, boxes, scores=None, fps=10, indices=None):
    boxes = np.asarray(boxes, dtype=float)
    if boxes.ndim == 3:
        boxes = boxes[None]
    scores = np.asarray(scores, dtype=float) if scores is not None else np.full(boxes.shape[:-1], .9)
    if scores.ndim == 2:
        scores = scores[None]
    return VideoContext({'queries': queries, 'width': 200, 'height': 120},
                        {'boxes': boxes, 'scores': scores,
                         'frame_idx': np.arange(len(boxes)) if indices is None else np.array(indices)}, fps)


def answer(ctx, prior, question, depth=''):
    from prototype.models.frame_geometry.parse import parse_depth
    target = parse_question(question)
    return solve(SimpleNamespace(qid=0, target_unit='m', category='3D' if depth else '2D'),
                 target, parse_prior(prior), parse_depth(depth), ctx, target['objects'], REFERENCE,
                 filter_visibility=True)


class ReferenceSelectionTest(unittest.TestCase):
    def fixture(self):
        return scene(['bus', 'person'], [[[10,20,110,80],[0,0,0,0]],
                                         [[180,60,200,110],[60,10,90,110]]], [[.9,0],[.95,.8]])

    def test_complete_reference_wins_over_clipped_high_score(self):
        result = answer(self.fixture(), 'height of person = 1.8 m', 'What is the length of the bus in m?')
        self.assertFalse(result['used_fallback'])
        self.assertAlmostEqual(result['prediction'], 1.8)
        self.assertTrue(result['prior_tracks'][0]['rejected_candidates'])
        self.assertEqual(result['tracks'][1]['observations'][0]['box'], [60,10,90,110])

    def test_explicit_right_reference_is_not_silently_replaced(self):
        result = answer(self.fixture(), 'height of person on the right = 1.8 m',
                        'What is the length of the bus in m?')
        self.assertTrue(result['used_fallback'])
        self.assertIn('clipped', result['prior_tracks'][0]['reason'])

    def test_only_clipped_reference_is_unavailable(self):
        ctx = scene(['bus','person'], [[[10,20,110,80]], [[180,60,200,110]]])
        result = answer(ctx, 'height of person = 1.8 m', 'What is the length of the bus in m?')
        self.assertTrue(result['used_fallback'])

    def test_multiple_complete_people_are_identified_as_ambiguous(self):
        ctx = scene(['bus','person'], [[[10,20,110,80],[0,0,0,0]],
                                     [[140,10,170,110],[60,10,90,110]]], [[.9,0],[.95,.8]])
        result = answer(ctx, 'height of person = 1.8 m', 'What is the length of the bus in m?')
        self.assertIn('reference_instance_ambiguous', result['flags'])


class PairedTrackingTest(unittest.TestCase):
    def test_right_high_score_does_not_duplicate_both_instances(self):
        ctx = scene(['boat','ruler'], [[[10,10,30,30],[50,10,70,30]],
                                     [[130,80,160,90],[0,0,0,0]]], [[.8,.95],[.9,0]])
        result = answer(ctx, 'length of ruler = 3 m', 'What is the distance between the two boats in m?')
        self.assertFalse(result['used_fallback'])
        self.assertAlmostEqual(result['prediction'], 4)

    def test_score_ranking_changes_preserve_two_separate_tracks(self):
        boxes = np.tile([[[10,10,30,30],[60,10,80,30]]], (12,1,1,1))
        scores = np.array([[[.95,.8]] if i % 2 else [[.8,.95]] for i in range(12)])
        ctx = scene(['sign'], boxes, scores)
        # The pair API must associate jointly rather than independently choosing max score.
        pair = getattr(ctx, 'pair', None)
        self.assertTrue(callable(pair))
        tracks, info = pair({'query':'sign','spatial':None})
        np.testing.assert_allclose(tracks[0]['box'][:,0], 10)
        np.testing.assert_allclose(tracks[1]['box'][:,0], 60)
        self.assertFalse(info['ambiguous'])

    def test_close_crossing_is_flagged_instead_of_claiming_certain_identity(self):
        boxes = np.array([[[[10,10,30,30],[60,10,80,30]]],
                          [[[25,10,45,30],[46,10,66,30]]],
                          [[[45,10,65,30],[20,10,40,30]]]])
        ctx = scene(['sign'],boxes)
        _,info = ctx.pair({'query':'sign','spatial':None})
        self.assertTrue(info['ambiguous'])


class DepthCalibrationTest(unittest.TestCase):
    def test_depth_units_are_converted_to_metres_not_silently_ignored(self):
        from prototype.models.frame_geometry.parse import parse_depth
        self.assertEqual(parse_depth('distance_boat = 150 cm')[0]['d'],1.5)
        self.assertEqual(parse_depth('distance_boat = 1.5 m')[0]['d'],1.5)
        self.assertEqual(parse_depth('distance_boat = 3 bananas'),[])

    def test_different_depths_do_not_share_one_pixel_scale(self):
        ctx = scene(['boat','ruler'], [[[90,50,110,70]], [[90,55,110,65]]])
        result = answer(ctx, 'length of ruler = 2 m', 'What is the length of the boat in m?',
                        'distance_ruler = 10 m\ndistance_boat = 20 m')
        self.assertAlmostEqual(result['prediction'], 4)
        self.assertEqual(result.get('calibration_status'), 'depth_calibrated')

    def test_off_axis_size_uses_axial_depth(self):
        ctx = scene(['boat','ruler'], [[[140,50,160,70]], [[90,55,110,65]]])
        result = answer(ctx, 'length of ruler = 2 m', 'What is the length of the boat in m?',
                        'distance_ruler = 10 m\ndistance_boat = 20 m')
        self.assertAlmostEqual(result['prediction'], 4 / np.sqrt(1.25), places=5)

    def test_missing_target_depth_does_not_reuse_reference_plane(self):
        ctx = scene(['boat','ruler'], [[[90,50,110,70]], [[90,55,110,65]]])
        result = answer(ctx, 'length of ruler = 2 m', 'What is the length of the boat in m?',
                        'distance_ruler = 10 m')
        self.assertTrue(result['used_fallback'])
        self.assertEqual(result['reason'], 'depth_missing_for_target')

    def test_incompatible_focal_calibrations_are_rejected(self):
        ctx = scene(['boat','ruler','marker'], [[[90,50,110,70]], [[90,55,110,65]], [[90,80,110,90]]])
        result = answer(ctx, 'length of ruler = 2 m; length of marker = 2 m',
                        'What is the length of the boat in m?',
                        'distance_ruler = 10 m\ndistance_marker = 20 m\ndistance_boat = 20 m')
        self.assertTrue(result['used_fallback'])
        self.assertEqual(result['reason'], 'incompatible_depth_calibrations')

    def test_pair_depth_is_bound_to_spatial_instance(self):
        from prototype.models.frame_geometry import calibration
        from prototype.models.frame_geometry.parse import parse_depth
        depth = parse_depth('distance_left_sign = 10 m\ndistance_right_sign = 20 m')
        track = {'t':np.array([0.]), 'box':np.array([[10,10,20,20]])}
        values, info = calibration.depth_values({'query':'sign','spatial':'left'}, depth, track)
        np.testing.assert_allclose(values, [10])
        values, info = calibration.depth_values({'query':'sign','spatial':None}, depth, track)
        self.assertIsNone(values)
        self.assertEqual(info['status'],'ambiguous_depth_instance')

    def test_single_timed_anchor_is_labeled_an_assumption_not_looming(self):
        from prototype.models.frame_geometry import calibration
        from prototype.models.frame_geometry.parse import parse_depth
        track = {'t':np.arange(6)/10, 'box':np.array([[10,10,20+i,20+i] for i in range(6)])}
        values, info = calibration.depth_values({'query':'boat','spatial':None},
                                                parse_depth('t=0 s, distance_boat = 10 m'), track)
        np.testing.assert_allclose(values, [10]*6)
        self.assertEqual(info['status'],'assumed_constant_from_single_anchor')

    def test_depth_is_not_extrapolated_beyond_timed_anchors(self):
        from prototype.models.frame_geometry.calibration import depth_values
        from prototype.models.frame_geometry.parse import parse_depth
        values,info = depth_values({'query':'boat','spatial':None},
                                  parse_depth('t=1 s, distance_boat = 10 m\nt=2 s, distance_boat = 12 m'),
                                  {'t':np.array([0.,1.,2.])})
        self.assertIsNone(values)
        self.assertEqual(info['status'],'outside_depth_support')

    def test_unqualified_target_cannot_consume_a_left_only_depth(self):
        from prototype.models.frame_geometry.calibration import depth_values
        from prototype.models.frame_geometry.parse import parse_depth
        values,info = depth_values({'query':'boat','spatial':None},parse_depth('distance_left_boat = 10 m'),
                                  {'t':np.array([0.])})
        self.assertIsNone(values)
        self.assertEqual(info['status'],'ambiguous_depth_instance')

    def test_one_generic_depth_cannot_be_reused_for_both_pair_members(self):
        from prototype.models.frame_geometry.calibration import depth_values
        from prototype.models.frame_geometry.parse import parse_depth
        for spatial in ('left','right'):
            values,info = depth_values({'query':'boat','spatial':spatial},parse_depth('distance_boat = 10 m'),
                                      {'t':np.array([0.])},ambiguous=True)
            self.assertIsNone(values)

    def test_solver_detects_multiple_single_target_candidates_before_depth_binding(self):
        ctx = scene(['boat','ruler'], [[[10,10,30,30],[50,10,70,30]],
                                     [[90,55,110,65],[0,0,0,0]]],[[.8,.95],[.9,0]])
        result = answer(ctx,'length of ruler = 2 m','What is the length of the boat in m?',
                        'distance_boat = 10 m\ndistance_ruler = 10 m')
        self.assertTrue(result['used_fallback'])
        self.assertEqual(result['reason'],'ambiguous_depth_instance')

    def test_same_query_reference_and_target_bind_different_explicit_depths(self):
        ctx = scene(['person'],[[[30,50,50,70],[140,50,160,70]]],[[.8,.95]])
        result = answer(ctx,'height of person on the left = 2 m',
                        'What is the height of the person on the right in m?',
                        'distance_left_person = 10 m\ndistance_right_person = 20 m')
        self.assertFalse(result['used_fallback'])
        self.assertAlmostEqual(result['focal_px'],80,places=5)
        self.assertAlmostEqual(result['prediction'],400/np.sqrt(8900),places=5)


class TemporalCalibrationTest(unittest.TestCase):
    def test_no_polynomial_extrapolation_outside_observed_support(self):
        from prototype.models.frame_geometry.measure import position_at
        t = np.arange(10)/10
        self.assertIsNone(position_at(t, np.column_stack([t,t]), 2.0))

    def test_instantaneous_prior_cannot_calibrate_an_unspecified_interval(self):
        t = np.arange(20)/10
        boat = np.column_stack([20+t*10,np.full(20,30),40+t*10,np.full(20,50)])
        signs = np.tile([[10,70,20,90],[70,70,80,90]], (20,1,1))
        boxes = np.stack([signs, np.stack([boat,np.zeros_like(boat)],axis=1)],axis=1)
        scores = np.tile([[.9,.8],[.9,0]], (20,1,1))
        result = answer(scene(['sign','boat'],boxes,scores), 'boat speed at 0.5 s = 1 m/s',
                        'What is the distance between the two signs in m?')
        self.assertTrue(result['used_fallback'])
        self.assertEqual(result['reason'], 'instantaneous_prior_requires_matching_time')

    def test_shared_dynamic_interval_and_distance_support_are_recorded(self):
        t = np.arange(20)/10
        person = np.column_stack([20+t*10,np.full(20,30),30+t*10,np.full(20,60)])
        signs = np.tile([[10,70,20,90],[70,70,80,90]], (20,1,1))
        boxes = np.stack([signs,np.stack([person,np.zeros_like(person)],axis=1)],axis=1)
        scores = np.tile([[.9,.8],[.9,0]],(20,1,1))
        result = answer(scene(['sign','person'],boxes,scores), 'walking speed = 1 m/s',
                        'What is the distance between the two signs in m?')
        self.assertFalse(result['used_fallback'])
        self.assertAlmostEqual(result['prediction'],6)
        self.assertGreater(result['temporal_support']['shared_frames'], 5)
        self.assertIn('fixed_camera', result['assumptions'])
        self.assertIn('distance_spread', result)

    def test_fit_does_not_bridge_an_unobserved_gap(self):
        from prototype.models.frame_geometry.measure import position_at
        t = np.array([0,.1,.2,.3,2,2.1,2.2,2.3])
        self.assertIsNone(position_at(t,np.column_stack([t,t]),1.0))

    def test_path_and_whole_window_acceleration_do_not_bridge_gaps(self):
        from prototype.models.frame_geometry.measure import path_length, window_accel
        t = np.array([0,.1,.2,.3,.4,10,10.1,10.2,10.3,10.4])
        positions = np.column_stack([t*t,t*0])
        self.assertIsNone(path_length(t,positions))
        self.assertIsNone(window_accel(t,positions))

    def test_gravity_is_recomputed_on_the_aligned_track(self):
        from prototype.models.frame_geometry.solver import _prior_px
        t = np.arange(1,9)/10
        y = 10+2*t*t
        track = {'t':t,'box':np.column_stack([np.full(8,20),y,np.full(8,30),y+10])}
        info = {'gravity_ay_px':16.0}
        value = _prior_px({'gravity':True},track,info,[])
        self.assertAlmostEqual(value,4)
        self.assertAlmostEqual(info['gravity_ay_px'],4)

    def test_dynamic_prior_uses_only_supported_overlap(self):
        from prototype.models.frame_geometry.calibration import align_dynamic
        def track(t):
            return {'t':np.array(t),'box':np.zeros((len(t),4)),'score':np.ones(len(t))}
        target = track(np.arange(5,15)/10)
        prior = track(np.arange(20)/10)
        targets,reference,info = align_dynamic([target],prior,{'times':{}},{'times':{}})
        np.testing.assert_allclose(reference['t'],np.arange(5,15)/10)
        self.assertEqual(info['shared_frames'],10)

    def test_gap_or_disjoint_intervals_do_not_supply_a_scale(self):
        from prototype.models.frame_geometry.calibration import align_dynamic
        def track(t):
            return {'t':np.array(t),'box':np.zeros((len(t),4)),'score':np.ones(len(t))}
        for target in (track([3,3.1,3.2]),track([0,.1,.2,1,1.1,1.2])):
            _,ref,info = align_dynamic([target],track(np.arange(20)/10),{'times':{}},{'times':{}})
            self.assertIsNone(ref)

    def test_observed_sign_drift_contradicts_fixed_camera_calibration(self):
        t = np.arange(20)/10
        person = np.column_stack([20+t*10,np.full(20,30),30+t*10,np.full(20,60)])
        signs = np.tile([[10,70,20,90],[70,70,80,90]],(20,1,1)).astype(float)
        signs[:,:,[0,2]] += (t*10)[:,None,None]
        boxes = np.stack([signs,np.stack([person,np.zeros_like(person)],axis=1)],axis=1)
        scores = np.tile([[.9,.8],[.9,0]],(20,1,1))
        result = answer(scene(['sign','person'],boxes,scores),'walking speed = 1 m/s',
                        'What is the distance between the two signs in m?')
        self.assertTrue(result['used_fallback'])
        self.assertEqual(result['reason'],'static_camera_assumption_contradicted')


if __name__ == '__main__':
    unittest.main()
