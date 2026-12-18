"""Offline sphere experiments with known 3D rotations and independent image centers."""
from dataclasses import replace
import unittest

import cv2
import numpy as np
from scipy.ndimage import map_coordinates

from algorithms_independent import Geometry
from algorithms_refine import refine_alignment_multi_roi
from algorithms_sphere import fit_sphere, sphere_motion


class SphereTests(unittest.TestCase):
    ref = Geometry((368., 428.), 320., (320., 320.), 0., 'circle', .2, 1., 650, .18)
    target = replace(ref, center=(435., 362.))

    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(768)
        texture = np.zeros((820, 820), np.float32)
        for sigma in (1.6, 5.):
            noise = rng.standard_normal(texture.shape).astype('f')
            band = cv2.GaussianBlur(noise, (0, 0), sigma)
            texture += band / band.std()
        cls.terrain = np.clip(31000 + 4400 * texture, 3000, 59000).astype(np.uint16)

    @staticmethod
    def disk(fit):
        c, s = np.cos(fit.angle), np.sin(fit.angle)
        basis = np.array([[c, -s], [s, c]])
        return basis @ np.diag(fit.axes) @ basis.T

    def project(self, fit, tilt, offset):
        # Invert an exact Rodrigues rotation of the visible hemisphere. The
        # projected surface and the limb have distinct known centers.
        y, x = np.indices(self.terrain.shape)
        disk = self.disk(fit)
        unit = (np.stack((x, y), axis=-1) - fit.center) @ np.linalg.inv(disk)
        terrain = unit - np.linalg.solve(disk, offset)
        depth = np.sqrt(np.maximum(0., 1 - np.sum(terrain**2, axis=-1)))
        rx, ry = np.array(tilt) / self.ref.radius
        rot = cv2.Rodrigues(np.array([-ry, rx, 0.]))[0]
        original = np.dstack((terrain, depth)) @ rot
        # Evaluate a continuous spline. Quantizing the renderer's coordinates
        # to the OpenCV interpolation table would bias subpixel ground truth.
        uv = 410 + self.ref.radius * original[..., :2]
        data = map_coordinates(self.terrain, [uv[..., 1], uv[..., 0]], order=3)
        data[np.sum(unit**2, axis=-1) > 1] = 0
        return data

    def offline(self, tilt, offset, target=None):
        fit = target or self.target
        ref = self.project(self.ref, (0., 0.), (0., 0.))
        image = self.project(fit, tilt, offset)
        # Known landmarks from the forward rotation supply independent AP
        # vectors. The trial fit itself only sees the two synthetic images.
        shapes = self.disk(self.ref), self.disk(fit)
        x, y = np.mgrid[-.5:.51:.25, -.5:.51:.25]
        landmarks = np.column_stack((x.ravel(), y.ravel(), np.sqrt(1-x*x-y*y).ravel()))
        rx, ry = np.array(tilt) / self.ref.radius
        rot = cv2.Rodrigues(np.array([-ry, rx, 0.]))[0]
        points = landmarks[:, :2] @ shapes[0]
        vectors = (landmarks @ rot.T)[:, :2] @ shapes[1] + offset - points
        info = {}
        motion, reason = sphere_motion(ref, image, (self.ref, fit), shapes,
                                       points + self.ref.center, vectors, 6, info)
        self.assertIsNotNone(motion, reason)
        return -motion, info

    def refine(self, offset):
        fit = self.target
        ref = self.project(self.ref, (0., 0.), (0., 0.))
        image = self.project(fit, (0., 0.), offset)
        shift = np.subtract(self.ref.center, fit.center)
        moved = cv2.warpAffine(image, np.column_stack((np.eye(2), shift)), image.shape[::-1])
        info = {}
        matrix, _, _, _ = refine_alignment_multi_roi(
            ref, moved, *self.ref.center, self.ref.radius, n_rois=24, roi_size=64,
            diagnostics=info, limb_pair=(self.ref, fit), original_target_gray=image)
        np.testing.assert_array_equal(matrix[:, :2], np.eye(2))
        return matrix[:, 2], info

    def test_separate_translation_from_surface_rotation(self):
        translation = np.array([.24, -.15])
        delta, info = self.offline((1.1, -.65), translation)
        self.assertEqual(info['model'], 'free')
        np.testing.assert_allclose(delta, -translation, atol=.06)
        np.testing.assert_allclose(info['surface_px'], [1.1, -.65], atol=.08)

    def test_surface_rotation_alone_does_not_move_an_aligned_center(self):
        delta, info = self.offline((.35, -.2), (0., 0.))
        self.assertEqual(info['model'], 'anchored')
        np.testing.assert_array_equal(delta, [0., 0.])

    def test_oblique_ellipse_and_reversed_tilt(self):
        target = replace(self.target, axes=(320.7, 319.), angle=.48)
        delta, info = self.offline((-.98, .57), (-.23, -.18), target)
        self.assertEqual(info['model'], 'free')
        np.testing.assert_allclose(delta, [.23, .18], atol=.05)

    def test_keep_affine_for_pure_motion_and_honor_limb_budget(self):
        for dx, expected in [(.29, True), (.83, False)]:
            with self.subTest(dx=dx):
                delta, info = self.refine((dx, .08))
                self.assertNotIn('sphere', info)
                self.assertEqual(info['accepted'], expected, info)
                if expected:
                    np.testing.assert_allclose(delta, [-dx, -.08], atol=.04)
                else:
                    np.testing.assert_array_equal(delta, [0., 0.])

    def test_offline_fit_reports_large_translation_even_when_tilt_opposes_it(self):
        delta, info = self.offline((-.85, .5), (.85, -.52))
        self.assertEqual(info['model'], 'free')
        np.testing.assert_allclose(delta, [-.85, .52], atol=.06)

    def test_ring_and_one_sided_points_cannot_separate_translation(self):
        angle = np.linspace(0., 2*np.pi, 140, endpoint=False)
        vectors = np.column_stack((np.cos(angle), np.sin(angle)))
        for xy in (.7 * vectors, vectors * (.72 + .002 * np.cos(angle*3))[:, None],
                   np.abs(vectors) * np.linspace(.2, .89, len(angle))[:, None]):
            motion = [.24, -.15] + np.sqrt(1. - np.sum(xy**2, axis=1))[:, None] * [1., -.7]
            fit, reason = fit_sphere(xy, motion, np.eye(2)*320, 320., {})
            self.assertIsNone(fit)
            self.assertTrue(reason)

    def test_leave_one_sector_out_prevents_a_shift_from_local_warp(self):
        y, x = np.mgrid[-.85:.86:.08, -.85:.86:.08]
        points = np.column_stack((x.ravel(), y.ravel()))
        points = points[np.linalg.norm(points, axis=1) < .88]
        z = np.sqrt(1 - np.sum(points**2, axis=1))
        field = [.26, -.2] + z[:, None] * [.95, -.7]
        # The two sides of the disk have incompatible depth dependence.
        field[:, 0] += 1.5 * (z - .8) * np.sign(points[:, 0])
        info = {}
        fit, reason = fit_sphere(points, field, np.eye(2)*320, 320., info)
        self.assertGreater(info['leave_out_px'], .15, info)
        if fit is None:
            self.assertTrue(reason)
        else:
            self.assertEqual(info['model'], 'anchored')
            np.testing.assert_array_equal(fit[0], [0., 0.])
