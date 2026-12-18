"""Recover the output correction angle from independent lunar images."""
from dataclasses import replace
import unittest

import cv2
import numpy as np

from algorithms_independent import Geometry
from algorithms_rotation import estimate_rotation, prepare_rotation


class FieldRotationTests(unittest.TestCase):
    circle = Geometry((318.25, 446.75), 280., (280., 280.), 0.,
                      'circle', .25, 1., 500, .2)
    offset = replace(circle, center=(487.5, 323.25))
    ellipse = replace(offset, axes=(284., 272.), radius=np.sqrt(284.*272.),
                      angle=.67, model='unified-ellipse')

    @staticmethod
    def terrain(seed, center):
        rng = np.random.default_rng(seed)
        gray = np.full((800, 800), .46, np.float32)
        for sigma, contrast in ((1.6, .055), (5., .07), (17., .065)):
            noise = rng.standard_normal(gray.shape).astype(np.float32)
            data = cv2.GaussianBlur(noise, (0, 0), sigma)
            gray += data * (contrast / data.std())
        y, x = np.ogrid[:800, :800]
        disk = (x-center[0])**2 + (y-center[1])**2 <= 280.**2
        return np.rint(65535 * np.where(disk, np.clip(gray, .04, .9), 0)).astype(np.uint16)

    @classmethod
    def setUpClass(cls):
        cls.image = cls.terrain(618, cls.circle.center)
        cls.reference = prepare_rotation(cls.image, cls.circle)

    def project(self, ccw_degrees, target, source=None):
        # Rotate the terrain first, then project onto the target's oblique
        # ellipse. The ellipse's major axis is unrelated to the terrain angle.
        image = self.image if source is None else source
        rotation = cv2.getRotationMatrix2D((0., 0.), ccw_degrees, 1.)[:, :2]
        c, s = np.cos(target.angle), np.sin(target.angle)
        basis = np.array([[c, -s], [s, c]])
        scale = np.diag(target.axes) / self.circle.radius
        linear = basis @ scale @ basis.T @ rotation
        offset = target.center - linear @ self.circle.center
        return cv2.warpAffine(image, np.column_stack((linear, offset)),
                              image.shape[::-1], flags=cv2.INTER_CUBIC)

    def assert_correction(self, result, expected):
        self.assertTrue(result['accepted'], result)
        angle = result['angle_deg']
        self.assertTrue(-180. <= angle < 180., result)
        self.assertLess(abs((angle - expected + 180.) % 360. - 180.), .12, result)

    def assert_refused(self, result):
        self.assertFalse(result['accepted'], result)
        self.assertEqual(result['angle_deg'], 0.)
        self.assertTrue(result['reason'])

    def test_correction_undoes_target_rotation_independent_of_center(self):
        for degrees in (-31.92, 16.37, -179.94, 179.92):
            with self.subTest(target_ccw=degrees):
                image = self.project(degrees, self.offset)
                target = prepare_rotation(image, self.offset)
                self.assert_correction(estimate_rotation(self.reference, target), -degrees)

    def test_oblique_projection_exposure_and_gradient_preserve_original_pixels(self):
        target = self.project(-29.64, self.ellipse)
        gain = np.linspace(.14, .85, target.shape[1], dtype=np.float32)
        target = np.rint(1500 + gain * target).astype(np.uint16)
        original_ref, original_target = self.image.copy(), target.copy()
        ref = prepare_rotation(self.image, self.circle)
        tgt = prepare_rotation(target, self.ellipse)
        self.assert_correction(estimate_rotation(ref, tgt), 29.64)
        self.assert_correction(estimate_rotation(tgt, ref), -29.64)
        np.testing.assert_array_equal(self.image, original_ref)
        np.testing.assert_array_equal(target, original_target)

    def test_blank_and_unrelated_targets_do_not_change_other_results(self):
        valid = prepare_rotation(self.project(8.2, self.offset), self.offset)
        before = estimate_rotation(self.reference, valid)
        self.assert_correction(before, -8.2)
        unrelated = self.terrain(1772, self.offset.center)
        for image in (np.zeros_like(self.image), unrelated):
            target = prepare_rotation(image, self.offset)
            self.assert_refused(estimate_rotation(self.reference, target))
            self.assert_refused(estimate_rotation(target, self.reference))
        after = estimate_rotation(self.reference, valid)
        self.assert_correction(after, -8.2)
        self.assertAlmostEqual(before['angle_deg'], after['angle_deg'], places=6)

    def test_two_equally_good_angles_are_ambiguous(self):
        # Exact 180-degree symmetry about the pixel grid's midpoint.
        fit = replace(self.circle, center=(399.5, 399.5))
        image = self.terrain(321, fit.center)
        repeated = np.maximum(image, image[::-1, ::-1])
        target = np.ascontiguousarray(np.rot90(repeated))
        self.assert_refused(estimate_rotation(prepare_rotation(repeated, fit),
                                              prepare_rotation(target, fit)))


if __name__ == '__main__':
    unittest.main()
