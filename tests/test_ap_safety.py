"""Alignment points may support one residual translation after limb fitting."""
from dataclasses import replace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from algorithms_independent import Geometry
from algorithms_refine import _limb_weight, refine_alignment_multi_roi
from pipeline import _refine_translation


class AlignmentPointSafetyTests(unittest.TestCase):
    center = (320, 320)
    radius = 260
    offset = (.55, -.4)

    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(123)
        cls.terrain = cv2.GaussianBlur(
            rng.normal(100, 40, (640, 640)).astype(np.float32), (0, 0), 1.5)
        cls.cloud = 4 * cv2.GaussianBlur(
            rng.normal(0, 25, (640, 640)).astype(np.float32), (0, 0), 4.)
        cls.y, cls.x = np.ogrid[:640, :640]
        cls.disk = (cls.x - 320)**2 + (cls.y - 320)**2 <= cls.radius**2

    def move(self, image, offset, angle=0.):
        matrix = cv2.getRotationMatrix2D(self.center, angle, 1.)
        matrix[:, 2] += offset
        return cv2.warpAffine(image, matrix, image.shape[::-1])

    def check_translation(self, reference, target, *, accept):
        info = {}
        matrix, _, _, rotation = refine_alignment_multi_roi(
            reference, target, *self.center, self.radius, roi_size=64,
            n_rois=24, diagnostics=info)
        np.testing.assert_array_equal(matrix[:, :2], np.eye(2))
        self.assertEqual(rotation, 0.)
        self.assertEqual(info['accepted'], accept, info)
        if accept:
            self.assertLess(np.linalg.norm(matrix[:, 2] + self.offset), .15, info)
        else:
            self.assertTrue(info['reason'])
            np.testing.assert_array_equal(matrix[:, 2], [0., 0.])

    def test_moving_cloud_cannot_drag_stationary_terrain(self):
        ground = 100 + .25 * (self.terrain - 100)
        reference = np.where(self.disk, ground + self.cloud, 0)
        target = np.where(self.disk, ground + self.move(self.cloud, (2.5, -2.)), 0)
        self.check_translation(reference, target, accept=False)

    def test_diagonal_half_disk_spans_three_quadrants_but_excludes_center(self):
        visible = self.disk & (self.x + self.y < 590)
        reference = np.where(visible, self.terrain * 280, 0).astype(np.uint16)
        self.check_translation(reference, self.move(reference, self.offset), accept=False)

    def test_shared_terrain_with_different_clipping_and_tone_curves(self):
        reference = np.where(self.disk, self.terrain * 280, 0).astype(np.uint16)
        nonlinear = np.where(self.disk, 5000 + 15000 * (self.terrain / 100)**2, 0)
        target = self.move(nonlinear, self.offset).astype(np.uint16)
        # The two exposures lose different corners. Shared features still
        # surround the center on all sides, with headroom for whole AP boxes.
        reference[self.disk & (self.x > 480) & (self.y < 320)] = 65535
        reference[(self.x < 160) & (self.y >= 320)] = 0
        target[self.disk & (self.x < 160) & (self.y < 320)] = 65535
        target[(self.x > 480) & (self.y >= 320)] = 0
        self.check_translation(reference, target, accept=True)

    def test_small_field_rotation_yields_only_the_translation_at_center(self):
        reference = np.where(self.disk, self.terrain, 0)
        target = self.move(reference, self.offset, angle=.4)
        self.check_translation(reference, target, accept=True)

    def test_ellipse_change_is_explained_without_warping_the_output(self):
        ref = Geometry(self.center, 260., (260., 260.), 0., 'circle', .25, 1., 500, .6)
        target = replace(ref, radius=np.sqrt(261 * 258), axes=(261., 258.), angle=.6)
        # Independent known transform: anisotropic scale in an oblique basis,
        # small field rotation, and a separate residual translation at center.
        s, c = np.sin(target.angle), np.cos(target.angle)
        basis = np.array([[c, -s], [s, c]])
        field = cv2.getRotationMatrix2D((0, 0), -.45, 1.)[:, :2]
        linear = basis @ np.diag([261/260, 258/260]) @ basis.T @ field
        matrix = np.column_stack((linear, self.center - linear @ self.center + self.offset))
        image = np.where(self.disk, self.terrain, 0)
        changed = cv2.warpAffine(image, matrix, image.shape[::-1])
        for a, b, first, second, sign in [(image, changed, ref, target, -1),
                                         (changed, image, target, ref, 1)]:
            info = {}
            transform, _, _, rotation = refine_alignment_multi_roi(
                a, b, *self.center, first.radius, roi_size=64, n_rois=24,
                diagnostics=info, limb_pair=(first, second))
            self.assertTrue(info['accepted'], info)
            np.testing.assert_array_equal(transform[:, :2], np.eye(2))
            self.assertEqual(rotation, 0.)
            np.testing.assert_allclose(transform[:, 2], sign * np.asarray(self.offset), atol=.1)
            self.assertAlmostEqual(info['shape_change_px'], 2., places=5)
            self.assertGreater(abs(info['tangential_drift_at_radius_px']), 1.5)

    def test_strong_texture_cannot_overrule_reliable_limb(self):
        reference = np.where(self.disk, self.terrain, 0)
        target = self.move(reference, (22.35, -21.7))
        fit = Geometry(self.center, 260., (260., 260.), 0., 'circle', .2, .8, 200, .2)
        target_fit = replace(fit, center=(340., 300.))
        info = {}
        shift = np.array([-20., 20.])
        actual = _refine_translation(reference, target, self.center, 260, shift, info,
                                     limb_pair=(fit, target_fit))
        self.assertFalse(info['accepted'], info)
        self.assertGreater(info['inliers'], 12)
        self.assertGreater(np.linalg.norm(info['proposed_px']), info['limit_px'])
        np.testing.assert_array_equal(info['correction'], [0., 0.])
        np.testing.assert_array_equal(actual, shift)

    def test_incompatible_or_rejected_limbs_short_circuit_texture_matching(self):
        fit = Geometry(self.center, 260., (260., 260.), 0., 'circle', .2, .8, 200, .2)
        for target in (replace(fit, axes=(260., 253.)), replace(fit, reasons=['短弧'])):
            info = {}
            with patch('algorithms_refine._prepare', side_effect=AssertionError):
                matrix, *_ = refine_alignment_multi_roi(
                    self.terrain, self.terrain, *self.center, self.radius, diagnostics=info,
                    limb_pair=(fit, target))
            self.assertFalse(info['accepted'], info)
            self.assertIn('月缘', info['reason'])
            np.testing.assert_array_equal(matrix[:, 2], [0., 0.])

    def test_correction_fades_at_both_limits_without_using_other_frames(self):
        weights = [_limb_weight(distance, 1., .1) for distance in (.09, .15, .3, .875, 1.)]
        np.testing.assert_allclose(weights, [0., .5, 1., .5, 0.])


if __name__ == '__main__':
    unittest.main()
