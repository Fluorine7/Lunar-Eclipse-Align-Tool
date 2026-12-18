"""Output orientation is optional, independent of AP and of other targets."""
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from algorithms_independent import Analysis, Geometry
import pipeline


class RotatedTerrainTests(unittest.TestCase):
    @staticmethod
    def disk(center, angle, residual, axes=(260., 260.)):
        """Generate an oriented disk with a known target-axis terrain shift."""
        rng = np.random.default_rng(891)
        noise = rng.standard_normal((768, 768)).astype(np.float32)
        texture = cv2.GaussianBlur(noise, (0, 0), 2.)
        texture = 31000 + 4300 * texture / texture.std()
        y, x = np.ogrid[:768, :768]
        cx, cy = center
        c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
        u = (c * (x - cx) - s * (y - cy)) / axes[0]
        v = (s * (x - cx) + c * (y - cy)) / axes[1]
        distance = 260 * np.hypot(u, v)
        coverage = np.clip(260.5 - distance, 0., 1.)
        # Shift the terrain without moving the limb.
        dx, dy = residual
        mx = 384 + 260 * (u - (c * dx - s * dy) / axes[0])
        my = 384 + 260 * (v - (s * dx + c * dy) / axes[1])
        terrain = cv2.remap(texture, mx.astype('f'), my.astype('f'), cv2.INTER_LINEAR)
        return np.rint(coverage * np.where(distance < 244, terrain, 31000)).astype(np.uint16)

    def align(self, ref, target, rotate=False, expected_compensated=1):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / 'input'
            source.mkdir()
            path = source / 'ref.tif'
            self.assertTrue(cv2.imwrite(str(path), ref))
            self.assertTrue(cv2.imwrite(str(source / 'target.tif'), target))
            out = Path(tmp) / 'out'
            report = pipeline.align_moon_images_incremental(
                str(source), str(out), (245, 275, 50, 30), reference_image_path=str(path),
                use_advanced_alignment=True, correct_field_rotation=rotate, workers=1)
            self.assertIsNotNone(report)
            self.assertEqual(report['ap_rotation_compensated_frames'], expected_compensated)
            row = next(r for r in report['frames'] if r['file'] == 'target.tif')
            self.assertEqual(row['status'], 'saved', row)
            return row, cv2.imread(str(out / 'aligned_target.tif'), cv2.IMREAD_UNCHANGED)

    def test_ap_recovers_target_axis_residual_without_rotating_the_saved_image(self):
        ref = self.disk((324., 418.), 0., (0., 0.))
        target = self.disk((449., 306.), -31.92, (.18, -.13))
        row, saved = self.align(ref, target)
        ap = row['texture_refinement']
        self.assertTrue(ap['accepted'], ap)
        np.testing.assert_allclose(row['shift'], [-125.18, 112.13], atol=.055)
        np.testing.assert_allclose(np.add(row['limb_shift'], ap['correction']), row['shift'])
        shift = np.float32([[1, 0, row['shift'][0]], [0, 1, row['shift'][1]]])
        expected = cv2.warpAffine(target, shift, (768, 768), flags=cv2.INTER_LANCZOS4)
        np.testing.assert_array_equal(saved, expected)

    def align_with_known_centers(self, ref, target, *, rotate=True, expected_compensated=1):
        fits = [Geometry(c, 260., (260., 260.), 0., 'circle', .25, 1., 720, .08)
                for c in [(324., 418.), (449., 306.)]]
        with patch.object(pipeline, 'analyze_lunar_frame',
                          side_effect=[Analysis(fit, 'test', {}) for fit in fits]):
            return self.align(ref, target, rotate=rotate, expected_compensated=expected_compensated)

    def test_noisy_terrain_keeps_the_known_roll_instead_of_falling_back_to_zero(self):
        ref = cv2.GaussianBlur(self.disk((324., 418.), 0., (0., 0.)), (0, 0), 2.)
        target = cv2.GaussianBlur(self.disk((449., 306.), 1.5, (0., 0.)), (0, 0), 2.)
        noise = np.random.default_rng(861).normal(0., 18500., target.shape)
        target = np.clip(target + noise, 0, 65535).astype(np.uint16)
        row, saved = self.align_with_known_centers(ref, target)
        self.assertTrue(row['field_rotation']['accepted'], row)
        self.assertAlmostEqual(row['field_rotation']['angle_deg'], -1.5, delta=.1)
        self.assertEqual(row['shift'], row['limb_shift'])
        expected = cv2.warpAffine(target, np.array(row['matrix']), (768, 768), flags=cv2.INTER_LANCZOS4)
        np.testing.assert_array_equal(saved, expected)

    def test_dark_center_can_use_an_outer_arc_but_not_a_narrow_sliver(self):
        ref = self.disk((324., 418.), 0., (0., 0.))
        target = self.disk((449., 306.), -23., (0., 0.))
        y, x = np.ogrid[:768, :768]
        radius = np.hypot(y - 306., x - 449.)
        angle = np.abs(np.degrees(np.arctan2(y - 306., x - 449.)))
        for width, expected in [(115, True), (42, False)]:
            with self.subTest(width=width):
                faint = np.where((radius > .60 * 260) & (angle < width / 2), target, 0)
                row, _ = self.align_with_known_centers(ref, faint, expected_compensated=int(expected))
                info = row['field_rotation']
                self.assertEqual(info['accepted'], expected, info)
                self.assertAlmostEqual(info['angle_deg'], 23. if expected else 0., delta=.1)

    def rim_check(self, offset, terrain=(.72, -.48), hide_rim=False, *,
                  color=False, conflict=False, rotate=False, partial_color=False):
        # Known initial centers allow a controlled subpixel error in the target
        # limb. Terrain moves much farther than the rim, with substantial roll.
        ref = self.disk((324., 418.), 0., (0., 0.))
        center = np.add((449., 306.), offset)
        target = self.disk(center, -23., terrain)
        if hide_rim:
            y, x = np.ogrid[:768, :768]
            target[(np.hypot(x - center[0], y - center[1]) > 250) & (x < center[0])] = 0
        if color:
            def channels(img, red):
                bgr = cv2.merge([img // 2, img, red])
                return cv2.GaussianBlur(bgr, (0, 0), 1.2)
            ref = channels(ref, ref)
            red = self.disk((448.97, 306.), -23., terrain) if conflict else target
            target = channels(target, red)
            if partial_color:
                # Each color has >75% coverage, but on different arcs. At
                # these distances the texture used by AP is untouched.
                y, x = np.ogrid[:768, :768]
                phi = np.arctan2(y - center[1], x - center[0]) % np.pi
                rim = np.hypot(y - center[1], x - center[0]) > 248
                for channel in range(3):
                    missing = (phi * 6 / np.pi - channel / 3) % 1 < .15
                    target[:, :, channel][rim & missing] = 0
        row, saved = self.align_with_known_centers(ref, target, rotate=rotate)
        check = row['texture_refinement']
        self.assertGreater(np.linalg.norm(check['proposed_px']), check['limit_px'])
        matrix = (np.array(row['matrix']) if rotate else
                  np.column_stack((np.eye(2), row['shift'])).astype('f'))
        expected = cv2.warpAffine(target, matrix, target.shape[:2][::-1], flags=cv2.INTER_LANCZOS4)
        np.testing.assert_array_equal(saved, expected)
        return row, check

    def test_over_budget_terrain_only_confirms_an_independent_small_rim_shift(self):
        row, check = self.rim_check((.075, -.05))
        self.assertTrue(check['accepted'], check)
        rim = check['limb_recheck']
        self.assertTrue(rim['accepted'])
        self.assertTrue(np.all(np.asarray(rim['after_px']) <= .98 * np.asarray(rim['before_px'])))
        np.testing.assert_allclose(row['shift'], [-125.075, 112.05], atol=.025)
        self.assertLessEqual(np.linalg.norm(check['correction']), .1)

    def test_reject_over_budget_texture_with_stationary_opposite_or_obscured_rim(self):
        for offset, hide in [((0., 0.), False), ((-.075, .05), False), ((.075, -.05), True)]:
            with self.subTest(offset=offset, hide=hide):
                row, check = self.rim_check(offset, hide_rim=hide)
                self.assertFalse(check['accepted'], check)
                self.assertFalse(check['limb_recheck']['accepted'])
                self.assertEqual(row['shift'], row['limb_shift'])

    def test_tiny_color_rim_error_moves_only_the_supported_axis(self):
        for offset, rotate in [((1/32, 0.), False), ((1/32, 0.), True), ((0., -1/32), False)]:
            with self.subTest(offset=offset, rotate=rotate):
                row, ap = self.rim_check(offset, color=True, rotate=rotate)
                self.assertTrue(ap['accepted'], ap)
                self.assertFalse(ap['limb_recheck']['accepted'])
                self.assertTrue(ap['axis_recheck']['accepted'])
                np.testing.assert_array_equal(ap['correction'], np.negative(offset))
                np.testing.assert_array_equal(row['shift'], np.subtract(row['limb_shift'], offset))

    def test_tiny_rim_shift_needs_consistent_color_evidence(self):
        row, ap = self.rim_check((.05, 0.), color=True, conflict=True)
        self.assertFalse(ap['accepted'], ap)
        self.assertEqual(row['shift'], row['limb_shift'])
        bands = ap['axis_recheck']['bands']
        self.assertGreater(bands['Y']['gain'], 0.)
        self.assertLess(bands['R']['gain'], 0.)
        for offset, color in [((0., 0.), True), ((1/32, 0.), False), ((-1/32, 0.), True)]:
            with self.subTest(offset=offset, color=color):
                row, ap = self.rim_check(offset, color=color)
                self.assertFalse(ap['accepted'], ap)
                self.assertEqual(row['shift'], row['limb_shift'])

    def test_tiny_rim_shift_needs_the_same_arcs_in_multiple_colors(self):
        row, ap = self.rim_check((1/32, 0.), color=True, partial_color=True)
        trial = ap['axis_recheck']
        self.assertTrue(all(s['diameters'] >= 540 for s in trial['bands'].values()), trial)
        self.assertLess(trial['common_diameters'], 540)
        self.assertFalse(ap['accepted'], ap)
        self.assertEqual(row['shift'], row['limb_shift'])

    def test_shape_rejection_reports_no_ap_resampling(self):
        ref = self.disk((324., 418.), 0., (0., 0.))
        target = self.disk((449., 306.), 38., (.18, -.13), axes=(265., 255.))
        row, _ = self.align(ref, target, expected_compensated=0)
        ap = row['texture_refinement']
        self.assertIn('月缘形状', ap['reason'])
        self.assertAlmostEqual(ap['rotation_estimate_deg'], -38., delta=.1)
        self.assertEqual(ap['reference_rotation_deg'], 0.)
        self.assertEqual(row['shift'], row['limb_shift'])

    def test_output_toggle_preserves_ap_for_rotated_oblique_ellipses(self):
        ref = self.disk((324., 418.), -18., (0., 0.), axes=(265., 255.))
        target = self.disk((449., 306.), 39., (-.12, .16), axes=(265., 255.))
        field, original_direction = self.align(ref, target)
        closeup, rotated = self.align(ref, target, rotate=True)
        ap = field['texture_refinement']
        self.assertTrue(ap['accepted'], ap)
        self.assertAlmostEqual(ap['reference_rotation_deg'], 57., delta=.1)
        self.assertLess(ap['shape_change_px'], .1)
        self.assertNotIn('field_rotation', field)
        self.assertEqual(field['shift'], closeup['shift'])
        self.assertEqual(ap, closeup['texture_refinement'])
        self.assertAlmostEqual(closeup['field_rotation']['angle_deg'], -57., delta=.1)
        np.testing.assert_allclose(closeup['shift'], [-124.88, 111.84], atol=.055)
        self.assertFalse(np.array_equal(original_direction, rotated))


class RotationPipelineTests(unittest.TestCase):
    reference = Geometry((300.25, 340.5), 240., (240., 240.), 0., 'circle', .2, 1., 400, .1)
    target = replace(reference, center=(355.5, 289.75))
    shift = np.subtract(reference.center, target.center)

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.source = Path(temp.name) / 'input'
        self.source.mkdir()
        self.output = Path(temp.name) / 'output'
        rng = np.random.default_rng(6439)
        pixels = rng.integers(1500, 63000, (640, 640), dtype=np.uint16)
        self.ref = cv2.GaussianBlur(pixels, (0, 0), 2.)
        m = cv2.getRotationMatrix2D(self.reference.center, -31.92, 1.)
        m[:, 2] -= self.shift
        self.image = cv2.warpAffine(self.ref, m, (640, 640))
        self.flat = np.full_like(pixels, 10000)

    def batch(self, **options):
        for name, image in [('ref', self.ref), ('target', self.image), ('flat', self.flat)]:
            self.assertTrue(cv2.imwrite(str(self.source / f'{name}.tif'), image))
        done = Mock()
        # Supply known geometry so flat test frames reach the optional step.
        with patch.object(pipeline, '_reference', return_value=(
                str(self.source / 'ref.tif'), self.ref, Analysis(self.reference, 'test', {}))), \
             patch.object(pipeline, 'analyze_lunar_frame',
                          side_effect=lambda *_: Analysis(self.target, 'test', {})), \
             patch.object(pipeline, 'log'):
            result = pipeline.align_moon_images_incremental(
                str(self.source), str(self.output), (230, 255, 50, 30),
                workers=1, completion_callback=done, **options)
        self.assertIsNotNone(result, done.call_args)
        self.assertTrue(done.call_args.args[0])
        self.message = done.call_args.args[1]
        report = json.loads((self.output / 'alignment-report.json').read_text(encoding='utf-8'))
        self.assertEqual(report['correct_field_rotation'], options.get('correct_field_rotation', False))
        self.assertTrue(all(r['status'] == 'saved' for r in report['frames']))
        np.testing.assert_array_equal(self.read('ref'), self.ref)
        return {r['file']: r for r in report['frames']}

    def read(self, name):
        return cv2.imread(str(self.output / f'aligned_{name}.tif'), cv2.IMREAD_UNCHANGED)

    def translated(self, image):
        m = np.float32([[1, 0, self.shift[0]], [0, 1, self.shift[1]]])
        return cv2.warpAffine(image, m, (640, 640), flags=cv2.INTER_LANCZOS4)

    def test_default_does_not_measure_or_change_orientation(self):
        with patch.object(pipeline, 'prepare_rotation') as prepare:
            rows = self.batch()
        prepare.assert_not_called()
        self.assertNotIn('field_rotation', rows['target.tif'])
        self.assertNotIn('alignment-review.txt', self.message)
        np.testing.assert_array_equal(self.read('target'), self.translated(self.image))

    def test_rotation_alone_renders_once_and_reports_translation_only_fallback(self):
        with patch.object(pipeline, '_refine_translation') as refine:
            rows = self.batch(correct_field_rotation=True)
        refine.assert_not_called()
        row = rows['target.tif']
        self.assertTrue(row['field_rotation']['accepted'])
        self.assertAlmostEqual(row['field_rotation']['angle_deg'], 31.92, delta=.1)
        np.testing.assert_allclose(row['shift'], self.shift)
        matrix = np.asarray(row['matrix'])
        np.testing.assert_allclose(matrix @ [*self.target.center, 1.], self.reference.center)
        saved = self.read('target')
        self.assertEqual(saved.dtype, np.uint16)
        self.assertEqual(saved[0, 0], 0)
        expected = cv2.warpAffine(self.image, matrix, (640, 640), flags=cv2.INTER_LANCZOS4)
        np.testing.assert_array_equal(saved, expected)
        self.assertFalse(rows['flat.tif']['field_rotation']['accepted'])
        np.testing.assert_array_equal(self.read('flat'), self.translated(self.flat))
        self.assertIn('请查看 alignment-review.txt', self.message)
        review = (self.output / 'alignment-review.txt').read_text(encoding='utf-8')
        self.assertIn('已经保存', review)
        self.assertIn('flat.tif', review)
        self.assertNotIn('target.tif', review)

    def test_unusable_reference_preserves_all_valid_translations(self):
        self.ref = self.flat
        with patch.object(pipeline, 'estimate_rotation') as estimate:
            rows = self.batch(correct_field_rotation=True)
        estimate.assert_not_called()
        for name in ('flat.tif', 'target.tif'):
            info = rows[name]['field_rotation']
            self.assertFalse(info['accepted'])
            self.assertIn('参考图', info['reason'])
        np.testing.assert_array_equal(self.read('target'), self.translated(self.image))

    def test_rotation_uses_final_shift_including_ap(self):
        shift = self.shift + [.3, -.6]
        matrix = pipeline._output_matrix(shift, self.reference.center, -42.)
        pivot = self.reference.center - shift
        np.testing.assert_allclose(matrix @ [*pivot, 1.], self.reference.center)
        np.testing.assert_allclose(matrix[:, :2].T @ matrix[:, :2], np.eye(2), atol=1e-12)

    def test_toggle_only_updates_automatic_folder(self):
        from ui import UniversalLunarAlignApp
        import tkinter as tk
        interp = tk.Tcl()
        app = UniversalLunarAlignApp.__new__(UniversalLunarAlignApp)
        app.input_var = tk.StringVar(interp, str(self.source))
        app.output_var = tk.StringVar(interp)
        app.correct_field_rotation = tk.BooleanVar(interp, False)
        app._suggest_output_folder(new_input=True)
        self.assertEqual(app.output_var.get(), str(self.source) + '_aligned_V151b')
        app.correct_field_rotation.set(True)
        app._suggest_output_folder()
        self.assertEqual(app.output_var.get(), str(self.source) + '_aligned_rotated_V151b')
        app.output_var.set(str(self.output))
        app.correct_field_rotation.set(False)
        app._suggest_output_folder()
        self.assertEqual(app.output_var.get(), str(self.output))
