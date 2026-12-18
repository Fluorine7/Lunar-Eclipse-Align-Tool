"""Flow measures the target's residual motion in the two limb-centered frames."""
from dataclasses import replace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

import algorithms_refine as ar
from algorithms_flow import estimate_flow
from algorithms_independent import Geometry
from pipeline import _refine_translation


class FlowSafetyTests(unittest.TestCase):
    ref_fit = Geometry((308., 432.), 280., (280., 280.), 0., 'circle', .25, 1., 500, .2)
    tgt_fit = replace(ref_fit, center=(447., 328.))

    @classmethod
    def setUpClass(cls):
        cls.y, cls.x = np.ogrid[:760, :760]
        cx, cy = cls.ref_fit.center
        cls.disk = (cls.x - cx)**2 + (cls.y - cy)**2 < cls.ref_fit.radius**2
        cls.terrain = cls.scene(309)

    @classmethod
    def scene(cls, seed):
        rng = np.random.default_rng(seed)
        terrain = np.full(cls.disk.shape, .48, np.float32)
        for sigma, contrast in ((1.7, .059), (6., .072)):
            noise = rng.standard_normal(cls.disk.shape).astype(np.float32)
            detail = cv2.GaussianBlur(noise, (0, 0), sigma)
            terrain += detail * (contrast / detail.std())
        return np.where(cls.disk, np.clip(terrain, .05, .9), 0.)

    def move(self, image, residual, angle=0., geometry=None):
        target = self.tgt_fit if geometry is None else geometry
        matrix = cv2.getRotationMatrix2D(self.ref_fit.center, angle, 1.)
        matrix[:, 2] += np.subtract(target.center, self.ref_fit.center) + residual
        return cv2.warpAffine(image, matrix, image.shape[::-1], flags=cv2.INTER_CUBIC)

    def measure(self, ref, target, residual):
        info = {}
        measured = estimate_flow(ref, target, self.ref_fit, self.tgt_fit, info)
        self.assertIsNotNone(measured, info)
        self.assertEqual(measured.shape, (2,))
        self.assertLess(np.linalg.norm(measured - residual), .12, info)
        self.assertGreaterEqual(info['matched'], info['inliers'])
        self.assertGreaterEqual(info['inliers'], 20)
        self.assertTrue(np.isfinite(info['leave_out_px']))
        return measured

    def reject(self, ref, target, geometry=None):
        info = {}
        measured = estimate_flow(ref, target, self.ref_fit, geometry or self.tgt_fit, info)
        self.assertIsNone(measured, info)
        self.assertTrue(info['reason'])

    def test_only_residual_after_large_independent_center_change(self):
        ref = np.rint(255 * self.terrain).astype(np.uint8)
        for residual in [(0., 0.), (.46, -.34), (-.37, .54)]:
            with self.subTest(residual=residual):
                self.measure(ref, self.move(ref, residual), residual)

    def test_uint16_rotation_and_different_local_illumination(self):
        ref = np.rint(65535 * self.terrain).astype(np.uint16)
        illumination = .28 + .84 * self.x / ref.shape[1]
        nonlinear = np.rint(65535 * illumination * self.terrain**1.45).astype(np.uint16)
        residual = (.39, -.28)
        target = self.move(nonlinear, residual, angle=.38)
        originals = ref.copy(), target.copy()
        self.measure(ref, target, residual)
        np.testing.assert_array_equal(ref, originals[0])
        np.testing.assert_array_equal(target, originals[1])

    def test_underexposed_16bit_has_useful_lower_bits(self):
        image = np.rint(1023 * self.terrain).astype(np.uint16)
        self.measure(image, self.move(image, (.32, -.18)), (.32, -.18))

    def test_reject_one_sided_saturated_or_unrelated_terrain(self):
        ref = np.rint(255 * self.terrain).astype(np.uint8)
        cx, cy = self.ref_fit.center
        half = np.where(self.x - cx + self.y - cy < -55, ref, 0)
        saturated = np.where(self.disk, 255, 0).astype(np.uint8)
        unrelated = np.rint(255 * self.scene(92)).astype(np.uint8)
        for label, scene in [('one side', half), ('clipped', saturated), ('unrelated', unrelated)]:
            with self.subTest(label=label):
                self.reject(ref, self.move(scene, (.45, -.23)))

    def test_crop_at_frame_corner_cannot_supply_a_center(self):
        ref = np.rint(255 * self.terrain).astype(np.uint8)
        for center in [(3., 4.), (756., 757.)]:
            with self.subTest(center=center):
                fit = replace(self.tgt_fit, center=center)
                self.reject(ref, self.move(ref, (.1, .2), geometry=fit), fit)

    def test_interleaved_pair_does_not_influence_the_next_measurement(self):
        ref = np.rint(255 * self.terrain).astype(np.uint8)
        residual = (.3, -.2)
        target = self.move(ref, residual)
        before = self.measure(ref, target, residual)
        other = np.rint(255 * self.scene(91)).astype(np.uint8)
        self.measure(other, self.move(other, (-.42, .38)), (-.42, .38))
        self.reject(ref, np.zeros_like(target))
        np.testing.assert_allclose(self.measure(ref, target, residual), before, atol=1e-5)

    def test_flow_only_on_incomplete_ap_coverage_and_still_obeys_limb_limit(self):
        ref = np.rint(65535 * self.terrain).astype(np.uint16)
        pair = self.ref_fit, self.tgt_fit
        shift = np.subtract(pair[0].center, pair[1].center)
        select = ar._select_rois

        # Simulate sparse APs landing on one side. All matching, flow,
        # geometry comparisons and the final translation run normally.
        def one_side(first, second, cx, cy, radius, box, count, search):
            points = select(first, second, cx, cy, radius, box, count, search)
            return [(x, y) for x, y in points if x + box / 2 < cx]

        def run(residual):
            info = {}
            actual = _refine_translation(ref, self.move(ref, residual, angle=.18),
                                         pair[0].center, pair[0].radius, shift, info, limb_pair=pair)
            return actual, info

        with patch.object(ar, 'estimate_flow', side_effect=AssertionError('unexpected retry')):
            _, info = run((.32, -.18))
            self.assertTrue(info['accepted'], info)
            self.assertEqual(info['method'], 'ap')
            _, info = run((.9, -.63))
            self.assertFalse(info['accepted'])
            self.assertEqual(info['method'], 'ap')

        with patch.object(ar, '_select_rois', side_effect=one_side):
            actual, info = run((.32, -.18))
            self.assertNotIn('sphere', info)
            self.assertTrue(info['accepted'], info)
            self.assertEqual(info['method'], 'flow')
            self.assertLess(info['ap']['hull_margin_r'], 0.)
            self.assertGreaterEqual(info['hull_margin_r'], .05)
            self.assertGreaterEqual(info['ap_agree'], 6)
            np.testing.assert_allclose(actual, shift - [.32, -.18], atol=.08)
            actual, info = run((.9, -.63))
            self.assertFalse(info['accepted'], info)
            self.assertEqual(info['method'], 'flow')
            self.assertIn('超出', info['reason'])
            np.testing.assert_array_equal(actual, shift)

            # The raw proposal clears the stability floor, but confidence
            # tapering near the limb limit makes the applied amount too small.
            def marginal(*args):
                args[-1].update(leave_out_px=.12, matched=80, inliers=75, mean_zncc=.9)
                return np.array([.55, 0.]), ''

            with patch.object(ar, '_flow_motion', side_effect=marginal):
                actual, info = run((.32, -.18))
                self.assertFalse(info['accepted'], info)
                self.assertIn('加权', info['reason'])
                np.testing.assert_array_equal(actual, shift)

    def test_flow_field_conflicting_with_shape_or_ap_cannot_move_center(self):
        points = [(180, y) for y in range(300, 550, 30)]
        vectors = [(0., 0.)] * len(points)
        pair = self.ref_fit, self.tgt_fit
        shapes = (np.eye(2) * self.ref_fit.radius,) * 2
        for gradient, motion, why in [(np.diag([3., -2.]), [.1, .1], '月缘'),
                                      (np.zeros((2, 2)), [.31, .04], 'AP')]:
            def measure(ref, tgt, g, h, info):
                info.update(gradient_px=gradient.tolist())
                return np.asarray(motion)
            with self.subTest(why=why), patch.object(ar, 'estimate_flow', side_effect=measure):
                actual, reason = ar._flow_motion(None, None, pair, shapes, points, vectors,
                                                 [1.] * len(points), 6, {})
                self.assertIsNone(actual)
                self.assertIn(why, reason)

    def test_one_sided_matches_with_systematic_scale_disagreement_do_not_retry(self):
        points = [(180, y) for y in range(300, 550, 30)]
        vectors = [(0., 0.)] * len(points)
        info = {}
        value, why = ar._ap_motion(vectors, [(.38, 0.)]*len(points), vectors, points,
                                   [1.]*len(points), self.ref_fit.center, self.ref_fit.radius,
                                   (np.eye(2)*self.ref_fit.radius,)*2, 6, info)
        self.assertIsNone(value)
        self.assertIn('尺度', why)
        self.assertFalse(info.get('coverage_insufficient'))


if __name__ == '__main__':
    unittest.main()
