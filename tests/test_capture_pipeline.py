"""Metadata may organize frames, never supply their geometry or pixels."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from algorithms_independent import Analysis, Geometry
import pipeline


def metadata(second, exposure=.01):
    return dict(capture_time=f'2022-11-08T17:01:{second:02d}.500000',
                capture_time_utc=None, time_basis='camera-local', time_source='DateTimeOriginal',
                exposure_seconds=exposure, iso=100., f_number=4., focal_length_mm=400.,
                camera_make='Test', camera_model='Camera', width=64, height=64, warnings=[])


class CapturePipelineTests(unittest.TestCase):
    def run_batch(self, root, captures, degraded=False, experimental=False):
        source, output = root / 'input', root / 'output'
        source.mkdir()
        fits, images = {}, {}
        for name, center, value in [('a.tif', (20., 40.), 40000),
                                    ('b.tif', (45., 18.), 28000),
                                    ('z.tif', (32., 32.), 35000)]:
            image = np.zeros((64, 64, 3), np.uint16)
            cv2.circle(image, tuple(map(int, center)), 12, (value, value, value), -1)
            cv2.imwrite(str(source / name), image)
            images[name] = image
            fits[name] = Geometry(center, 12., (12., 12.), 0., 'unified-ellipse', .2, .8, 200, .2)

        saved = {}

        def write(src, dst, image, *, diagnostics=None):
            saved[Path(src).name] = image.copy()
            diagnostics.update(status='degraded' if degraded else 'preserved',
                               preserved_tags=[] if degraded else ['DateTimeOriginal'],
                               warnings=['Test metadata failure'] if degraded else [])
            return True

        def load(path, params, strong_denoise):
            name = Path(path).name
            return images[name].copy(), Analysis(fits[name], 'test', {})

        with patch.object(pipeline, 'read_capture_metadata', side_effect=lambda path: captures[Path(path).name].copy()), \
             patch.object(pipeline, '_reference', return_value=(str(source / 'z.tif'), images['z.tif'],
                                                               Analysis(fits['z.tif'], 'test', {}))) as reference, \
             patch.object(pipeline, '_load_and_analyze', side_effect=load), \
             patch.object(pipeline, 'imwrite_with_exif', side_effect=write), \
             patch.object(pipeline, 'log'):
            report = pipeline.align_moon_images_incremental(
                str(source), str(output), (10, 15, 50, 25), workers=2,
                use_advanced_alignment=experimental)
        self.assertIsNotNone(report)
        self.assertEqual(reference.call_args.args[1], ['a.tif', 'b.tif', 'z.tif'])
        self.assertEqual(json.loads((output / 'alignment-report.json').read_text()), pipeline._report_value(report))
        return report, saved, output

    def test_time_order_and_groups_do_not_change_geometry_or_output(self):
        captures = {'a.tif': metadata(3, .04), 'b.tif': metadata(1, .01), 'z.tif': metadata(2, .02)}
        with tempfile.TemporaryDirectory() as first, tempfile.TemporaryDirectory() as second:
            ordered, pixels, output = self.run_batch(Path(first), captures)
            self.assertEqual(ordered['capture_order']['mode'], 'camera-local')
            self.assertEqual([r['file'] for r in ordered['frames']], ['b.tif', 'z.tif', 'a.tif'])
            self.assertFalse(ordered['capture_order']['geometry_uses_time'])
            self.assertEqual(len(ordered['exposure_groups']), 1)
            self.assertTrue(all(r['exposure_group'] for r in ordered['frames']))
            self.assertIn('HDR', (output / 'capture-summary.txt').read_text())
            self.assertIn('saved', (output / 'capture-summary.txt').read_text())
            changed = {name: info.copy() for name, info in captures.items()}
            changed['a.tif'].update(capture_time=None, time_basis='missing', time_source=None,
                                   warnings=['DateTimeOriginal missing'])
            fallback, other_pixels, _ = self.run_batch(Path(second), changed)
            self.assertEqual(fallback['capture_order']['mode'], 'filename')
            self.assertEqual([r['file'] for r in fallback['frames']], ['a.tif', 'b.tif', 'z.tif'])
            self.assertEqual(fallback['exposure_groups'], [])
            by_name = lambda report: {r['file']: (r['geometry'], r['shift'], r['status']) for r in report['frames']}
            self.assertEqual(by_name(ordered), by_name(fallback))
            for name in pixels:
                np.testing.assert_array_equal(pixels[name], other_pixels[name])
            self.assertEqual({r['file']: r['shift'] for r in ordered['frames']},
                             {'a.tif': [12., -8.], 'b.tif': [-13., 14.], 'z.tif': [0., 0.]})

    def test_metadata_write_warning_is_not_a_geometry_failure(self):
        captures = {'a.tif': metadata(1), 'b.tif': metadata(2), 'z.tif': metadata(3)}
        with tempfile.TemporaryDirectory() as folder:
            report, _, output = self.run_batch(Path(folder), captures, degraded=True)
            self.assertTrue(all(r['status'] == 'saved' for r in report['frames']))
            self.assertTrue(all(r['metadata_write']['status'] == 'degraded' for r in report['frames']))
            self.assertIn('Test metadata failure', (output / 'capture-summary.txt').read_text())
            self.assertNotIn('Test metadata failure', (output / 'alignment-review.txt').read_text())

    def test_experimental_texture_is_unchanged_by_capture_order(self):
        captures = {'a.tif': metadata(3, .04), 'b.tif': metadata(1, .01), 'z.tif': metadata(2, .02)}
        changed = {'a.tif': metadata(1, .01), 'b.tif': metadata(3, .04), 'z.tif': metadata(2, .02)}
        with tempfile.TemporaryDirectory() as first, tempfile.TemporaryDirectory() as second:
            ordered, pixels, _ = self.run_batch(Path(first), captures, experimental=True)
            reordered, other_pixels, _ = self.run_batch(Path(second), changed, experimental=True)
            by_name = lambda report: {r['file']: (r['geometry'], r['shift'], r.get('texture_refinement'))
                                      for r in report['frames']}
            self.assertEqual(by_name(ordered), by_name(reordered))
            self.assertNotEqual([r['file'] for r in ordered['frames']],
                                [r['file'] for r in reordered['frames']])
            for name in pixels:
                np.testing.assert_array_equal(pixels[name], other_pixels[name])

    def test_capture_inventory_is_header_only_and_does_not_analyze(self):
        captures = {'a.tif': metadata(2), 'b.tif': metadata(1)}
        with patch.object(pipeline, 'read_capture_metadata', side_effect=lambda path: captures[Path(path).name]), \
             patch.object(pipeline, 'imread_unicode') as pixels, \
             patch.object(pipeline, 'analyze_lunar_frame') as detector, \
             patch.object(pipeline, 'log'), \
             patch.object(pipeline, 'time') as timer:
            timer.perf_counter.side_effect = [10., 10.02]
            ordered, _, summary, _ = pipeline._capture_inventory('/input', ['a.tif', 'b.tif'])
        self.assertEqual(ordered, ['b.tif', 'a.tif'])
        self.assertAlmostEqual(summary['scan_seconds'], .02)
        pixels.assert_not_called()
        detector.assert_not_called()


if __name__ == '__main__':
    unittest.main()
