"""Capture EXIF round trips without sacrificing TIFF image samples."""
import os
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import tifffile
from PIL import Image, ImageCms
from PIL.TiffImagePlugin import IFDRational

import utils_common


class MetadataWriteTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="lunar-metadata-")
        self.addCleanup(self.temporary.cleanup)
        self.icc = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        self.capture = {
            33434: IFDRational(1, 125), 33437: IFDRational(56, 10),
            34855: 800, 36867: "2026:09:07 20:35:14", 36881: "+08:00",
            37521: "012345", 37386: IFDRational(500, 1),
            37380: IFDRational(-2, 3),
        }

    def path(self, name):
        return os.path.join(self.temporary.name, name)

    def source(self, extension="tif", capture=None):
        exif = Image.Exif()
        exif[271], exif[272], exif[274] = "Test camera", "Test model", 6
        # This is an export/modification time, not the true capture time.
        exif[306] = "2026:10:03 09:30:00"
        exif[34665] = self.capture if capture is None else capture
        path = self.path("source." + extension)
        Image.new("RGB", (12, 10), (30, 60, 90)).save(
            path, exif=exif.tobytes(), icc_profile=self.icc)
        return path

    def assert_capture(self, path, capture=None):
        wanted = self.capture if capture is None else capture
        with Image.open(path) as image:
            exif = image.getexif()
            self.assertEqual(exif[274], 1)
            self.assertEqual(exif[271], "Test camera")
            self.assertEqual(exif[272], "Test model")
            self.assertEqual(image.info.get("icc_profile"), self.icc)
            self.assertIn(34665, exif)
            nested = exif.get_ifd(34665)
            for tag, value in wanted.items():
                self.assertIn(tag, nested)
                if isinstance(value, IFDRational):
                    self.assertAlmostEqual(float(nested[tag]), float(value), places=9)
                else:
                    self.assertEqual(nested[tag], value)
                self.assertNotIn(tag, exif, "capture tags belong in ExifIFD, not IFD0")

    def test_tiff_source_without_exif_byte_blob_is_read(self):
        source = self.source()
        with Image.open(source) as image:
            self.assertNotIn("exif", image.info)
            self.assertEqual(image.getexif().get_ifd(34665)[36867], self.capture[36867])
        output = self.path("output.tif")
        pixels = np.arange(10 * 12 * 3, dtype=np.uint16).reshape(10, 12, 3) * 137
        diagnostics = {}
        self.assertTrue(utils_common.imwrite_with_exif(source, output, pixels,
                                                       diagnostics=diagnostics))
        np.testing.assert_array_equal(tifffile.imread(output), pixels[:, :, ::-1])
        self.assertEqual(tifffile.imread(output).dtype, np.uint16)
        self.assert_capture(output)
        self.assertEqual(diagnostics["status"], "preserved")
        self.assertTrue(diagnostics["icc_preserved"])
        self.assertIn("DateTimeOriginal", diagnostics["preserved_tags"])
        with tifffile.TiffFile(output) as image:
            self.assertEqual(image.pages[0].tags[34665].value["DateTimeOriginal"],
                             self.capture[36867])

    def test_tiff_roundtrips_grayscale_bgr_bgra_in_8_and_16_bit(self):
        source = self.source()
        for dtype in (np.uint8, np.uint16):
            for channels in (1, 3, 4):
                with self.subTest(dtype=dtype, channels=channels):
                    pixels = np.arange(10 * 12 * channels).reshape(10, 12, channels)
                    pixels = (pixels * 37 % np.iinfo(dtype).max).astype(dtype)
                    if channels == 1:
                        pixels = pixels[:, :, 0]
                        expected = pixels
                    else:
                        expected = pixels[:, :, [2, 1, 0] + ([3] if channels == 4 else [])]
                    output = self.path(f"output-{np.dtype(dtype)}-{channels}.tif")
                    diagnostics = {}
                    self.assertTrue(utils_common.imwrite_with_exif(
                        source, output, pixels, diagnostics=diagnostics))
                    saved = tifffile.imread(output)
                    np.testing.assert_array_equal(saved, expected)
                    self.assertEqual(saved.dtype, dtype)
                    self.assert_capture(output)

    def test_jpeg_capture_and_profile_roundtrip(self):
        source = self.source("jpg")
        pixels = np.full((10, 12, 3), (20, 60, 100), np.uint8)
        output = self.path("output.jpg")
        diagnostics = {}
        self.assertTrue(utils_common.imwrite_with_exif(source, output, pixels,
                                                       diagnostics=diagnostics))
        self.assert_capture(output)
        saved = cv2.imread(output, cv2.IMREAD_UNCHANGED)
        np.testing.assert_allclose(saved.astype(float), pixels.astype(float), atol=2)
        self.assertEqual(diagnostics["status"], "preserved")

    def test_jpeg_grayscale_does_not_gain_colour_channels(self):
        source = self.source("jpg")
        pixels = np.full((10, 12), 80, np.uint8)
        output = self.path("gray.jpg")
        self.assertTrue(utils_common.imwrite_with_exif(source, output, pixels))
        with Image.open(output) as image:
            self.assertEqual(image.mode, "L")
        self.assert_capture(output)

    def test_exif_extended_iso_and_multiple_iso_values_roundtrip(self):
        capture = dict(self.capture)
        capture[34855], capture[34864], capture[34867] = (65535, 800), 3, 102400
        source = self.source(capture=capture)
        output = self.path("extended-iso.tif")
        self.assertTrue(utils_common.imwrite_with_exif(
            source, output, np.zeros((10, 12, 3), np.uint16)))
        self.assert_capture(output, capture)

    def test_no_exif_or_timezone_is_invented(self):
        source = self.path("plain.tif")
        pixels = np.arange(120, dtype=np.uint16).reshape(10, 12) * 503
        tifffile.imwrite(source, pixels, metadata=None)
        output = self.path("plain-output.tif")
        diagnostics = {}
        self.assertTrue(utils_common.imwrite_with_exif(source, output, pixels,
                                                       diagnostics=diagnostics))
        np.testing.assert_array_equal(tifffile.imread(output), pixels)
        with Image.open(output) as image:
            exif = image.getexif()
            self.assertEqual(exif[274], 1)
            self.assertNotIn(34665, exif)
        self.assertEqual(diagnostics["status"], "absent")
        self.assertEqual(diagnostics["preserved_tags"], [])
        capture = {33434: IFDRational(1, 60), 36867: "2026:09:07 20:35:14"}
        self.assertTrue(utils_common.imwrite_with_exif(self.source(capture=capture),
                                                       output, pixels))
        with Image.open(output) as image:
            nested = image.getexif().get_ifd(34665)
            self.assertNotIn(36881, nested)
            self.assertNotIn(37521, nested)

    def test_bad_source_metadata_keeps_exact_pixels(self):
        source = self.path("broken.tif")
        with open(source, "wb") as stream:
            stream.write(b"Not a TIFF / invalid EXIF")
        pixels = np.arange(120, dtype=np.uint16).reshape(10, 12) * 503
        output = self.path("broken-output.tif")
        diagnostics = {}
        self.assertTrue(utils_common.imwrite_with_exif(source, output, pixels,
                                                       diagnostics=diagnostics))
        np.testing.assert_array_equal(tifffile.imread(output), pixels)
        self.assertEqual(diagnostics["status"], "partial")
        self.assertTrue(diagnostics["warnings"])

    def test_invalid_nested_ifd_offset_keeps_pixels_and_reports_metadata_loss(self):
        import struct
        import warnings
        source = self.source()
        # Corrupt only the source ExifIFD pointer, leaving the image readable.
        with open(source, "r+b") as stream:
            header = stream.read(8)
            order = "<" if header[:2] == b"II" else ">"
            stream.seek(struct.unpack(order + "I", header[4:8])[0])
            count = struct.unpack(order + "H", stream.read(2))[0]
            for _ in range(count):
                entry_offset = stream.tell()
                entry = stream.read(12)
                if struct.unpack(order + "H", entry[:2])[0] == 34665:
                    stream.seek(entry_offset + 8)
                    stream.write(struct.pack(order + "I", 0xFFFFFFF0))
                    break
        pixels = np.arange(120, dtype=np.uint16).reshape(10, 12) * 503
        output = self.path("corrupt-ifd.tif")
        diagnostics = {}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.assertTrue(utils_common.imwrite_with_exif(source, output, pixels,
                                                           diagnostics=diagnostics))
        np.testing.assert_array_equal(tifffile.imread(output), pixels)
        self.assertEqual(diagnostics["status"], "partial")
        self.assertTrue(diagnostics["warnings"])

    def test_bad_individual_tag_does_not_drop_other_capture_tags(self):
        source = self.source(capture={34855: 800, 36867: "2026:09:07 20:35:14",
                                      37521: "bad\x00value"})
        output = self.path("bad-tag.tif")
        diagnostics = {}
        pixels = np.zeros((10, 12, 3), np.uint16)
        self.assertTrue(utils_common.imwrite_with_exif(source, output, pixels,
                                                       diagnostics=diagnostics))
        with Image.open(output) as image:
            capture = image.getexif().get_ifd(34665)
            self.assertEqual(capture[34855], 800)
            self.assertEqual(capture[36867], "2026:09:07 20:35:14")
            self.assertNotIn(37521, capture)
        self.assertEqual(diagnostics["status"], "partial")

    def test_exif_append_failure_reports_loss_without_losing_image(self):
        pixels = np.arange(120, dtype=np.uint16).reshape(10, 12) * 503
        output = self.path("failed-exif.tif")
        diagnostics = {}
        source = self.source()
        with patch.object(utils_common, "_append_tiff_exif_ifd", side_effect=ValueError("bad IFD")):
            self.assertTrue(utils_common.imwrite_with_exif(source, output, pixels,
                                                           diagnostics=diagnostics))
        np.testing.assert_array_equal(tifffile.imread(output), pixels)
        self.assertEqual(diagnostics["status"], "partial")
        self.assertNotIn("DateTimeOriginal", diagnostics["preserved_tags"])
        self.assertTrue(diagnostics["icc_preserved"])
        self.assertTrue(diagnostics["warnings"])

    def test_tiff_writer_fallback_reports_metadata_failure(self):
        source = self.source()
        pixels = np.arange(120, dtype=np.uint16).reshape(10, 12) * 503
        output = self.path("writer-fallback.tif")
        diagnostics = {}
        with patch.object(tifffile, "imwrite", side_effect=RuntimeError("writer unavailable")):
            self.assertTrue(utils_common.imwrite_with_exif(source, output, pixels,
                                                           diagnostics=diagnostics))
        np.testing.assert_array_equal(cv2.imread(output, cv2.IMREAD_UNCHANGED), pixels)
        self.assertEqual(diagnostics["status"], "failed")
        self.assertFalse(diagnostics["icc_preserved"])

    def test_jpeg_does_not_silently_downconvert_uint16_or_drop_alpha(self):
        source = self.source()
        for dtype, channels in ((np.uint16, 3), (np.uint8, 4)):
            with self.subTest(dtype=dtype, channels=channels):
                output = self.path(f"unsupported-{np.dtype(dtype)}-{channels}.jpg")
                diagnostics = {}
                pixels = np.zeros((10, 12, channels), dtype)
                self.assertFalse(utils_common.imwrite_with_exif(source, output, pixels,
                                                                diagnostics=diagnostics))
                self.assertEqual(diagnostics["status"], "failed")
                self.assertFalse(os.path.exists(output))

    def test_bigtiff_exif_offsets_are_valid(self):
        pixels = np.arange(120, dtype=np.uint16).reshape(10, 12)
        output = self.path("big.tif")
        tifffile.imwrite(output, pixels, bigtiff=True, metadata=None)
        utils_common._append_tiff_exif_ifd(output, self.capture)
        np.testing.assert_array_equal(tifffile.imread(output), pixels)
        with tifffile.TiffFile(output) as image:
            self.assertEqual(image.pages[0].tags[34665].value["DateTimeOriginal"],
                             self.capture[36867])


if __name__ == "__main__":
    unittest.main()
