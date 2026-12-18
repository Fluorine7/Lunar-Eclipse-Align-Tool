"""Original capture clocks and HDR candidates must not invent temporal evidence."""
from datetime import datetime, timedelta
import json
import math
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from PIL import Image, TiffImagePlugin

from image_metadata import group_exposures, order_captures, read_capture_metadata


def capture(seconds=0, exposure=.01, iso=100, aperture=8, mode="camera-local", camera=("Make", "Model")):
    time = (datetime(2022, 11, 8, 18) + timedelta(seconds=seconds)).isoformat()
    return {
        "capture_time": time if mode != "utc" else time + "+00:00",
        "capture_time_utc": time + "+00:00" if mode == "utc" else None,
        "time_basis": mode, "time_source": "DateTimeOriginal",
        "camera_make": camera[0], "camera_model": camera[1],
        "exposure_seconds": exposure, "iso": iso, "f_number": aperture,
        "warnings": [],
    }


class CaptureMetadataTests(unittest.TestCase):
    def metadata(self, tags=None, nested=None):
        exif = MagicMock()
        tags = tags or {}
        exif.__contains__.side_effect = lambda tag: tag in tags
        exif.get.side_effect = tags.get
        exif.get_ifd.return_value = nested or {}
        image = MagicMock()
        image.size = (6000, 4000)
        image.getexif.return_value = exif
        image.__enter__.return_value = image
        with patch("image_metadata.Image.open", return_value=image):
            result = read_capture_metadata("not-read-from-filesystem.tif")
        image.load.assert_not_called()
        exif.get_ifd.assert_called_once_with(34665)
        return result

    def test_nested_original_date_subsecond_and_camera(self):
        result = self.metadata(
            {306: "2026:10:03 12:00:00", 271: "NIKON\0", 272: b"D5300\0"},
            {36867: "2022:11:08 18:20:30", 37521: "001234567", 33434: (1, 60),
             34855: (400,), 33437: TiffImagePlugin.IFDRational(8, 1), 37386: 600},
        )
        self.assertEqual(result["capture_time"], "2022-11-08T18:20:30.001234567")
        self.assertIsNone(result["capture_time_utc"])
        self.assertEqual(result["time_basis"], "camera-local")
        self.assertEqual(result["camera_make"], "NIKON")
        self.assertEqual(result["camera_model"], "D5300")
        self.assertEqual(result["exposure_seconds"], 1 / 60)
        self.assertEqual(result["iso"], 400)
        self.assertEqual(result["f_number"], 8)
        self.assertEqual(result["focal_length_mm"], 600)
        self.assertEqual((result["width"], result["height"]), (6000, 4000))
        json.dumps(result, allow_nan=False)

    def test_utc_offset_crosses_day_without_losing_fraction(self):
        result = self.metadata(nested={36867: "2022:11:08 00:20:30", 37521: "123456789", 36881: "+08:00"})
        self.assertEqual(result["capture_time"], "2022-11-08T00:20:30.123456789+08:00")
        self.assertEqual(result["capture_time_utc"], "2022-11-07T16:20:30.123456789+00:00")
        self.assertEqual(result["time_basis"], "utc")
        negative = self.metadata(nested={36867: "2022:11:08 23:20:30", 36881: "-03:30"})
        self.assertEqual(negative["capture_time_utc"], "2022-11-09T02:50:30+00:00")

    def test_bad_date_is_invalid_not_digitized_export_or_file_date(self):
        for value in ("2022:02:30 12:00:00", "2022:11:08 24:00:00", "2022:11:08 12:00:60", "2022-11-08T12:00:00", 0):
            with self.subTest(value=value):
                result = self.metadata({306: "2022:11:08 12:00:00", 36868: "2022:11:08 12:00:00"}, {36867: value})
                self.assertEqual(result["time_basis"], "invalid")
                self.assertIsNone(result["capture_time"])
        result = self.metadata({306: "2022:11:08 12:00:00", 36868: "2022:11:08 12:00:00"})
        self.assertEqual(result["time_basis"], "missing")
        self.assertIsNone(result["time_source"])

    def test_invalid_offset_or_subsecond_never_becomes_local_clock(self):
        for tag, values in ((36881, ("08:00", "Z", "+24:00", "+08:60", "+8:00", "")),
                            (37521, (".12", "-1", "1.5", "abc", "", 12))):
            for value in values:
                with self.subTest(tag=tag, value=value):
                    result = self.metadata(nested={36867: "2022:11:08 12:00:00", tag: value})
                    self.assertEqual(result["time_basis"], "invalid")
                    self.assertIsNone(result["capture_time_utc"])
                    self.assertTrue(result["warnings"])

    def test_nonfinite_negative_zero_and_ambiguous_settings_are_rejected(self):
        for value in (0, -1, float("nan"), float("inf"), True, (1, 0), "bad"):
            with self.subTest(value=value):
                result = self.metadata(nested={33434: value, 33437: value, 37386: value})
                self.assertIsNone(result["exposure_seconds"])
                self.assertIsNone(result["f_number"])
                self.assertIsNone(result["focal_length_mm"])
                json.dumps(result, allow_nan=False)
        self.assertIsNone(self.metadata(nested={34855: (100, 200)})["iso"])

    def test_real_tiff_reads_original_ifd_and_ignores_mtime(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sample.tif"
            exif = {}
            exif[271], exif[272] = "Camera maker", "Camera model"
            exif[306] = "2026:10:03 12:00:00"
            exif[34665] = {
                36867: "2022:11:08 18:20:30", 37521: "12", 36881: "+08:00",
                33434: TiffImagePlugin.IFDRational(1, 125), 34855: 800,
            }
            Image.new("L", (12, 14), 20).save(path, tiffinfo=exif)
            os.utime(path, (1, 1))
            with patch("PIL.TiffImagePlugin.TiffImageFile.load", side_effect=AssertionError("pixel decode not allowed")):
                result = read_capture_metadata(path)
            self.assertEqual(result["capture_time"], "2022-11-08T18:20:30.12+08:00")
            self.assertEqual(result["exposure_seconds"], 1 / 125)
            self.assertEqual(result["iso"], 800)
            self.assertEqual((result["width"], result["height"]), (12, 14))
            exif = {}
            exif[306] = "2022:11:08 18:20:30"
            exif[34665] = {36868: "2022:11:08 18:20:30"}
            Image.new("L", (12, 14), 20).save(path, tiffinfo=exif)
            self.assertEqual(read_capture_metadata(path)["time_basis"], "missing")

    def test_unreadable_file_is_soft_metadata_failure(self):
        with patch("image_metadata.Image.open", side_effect=OSError("bad header")):
            result = read_capture_metadata("missing.png")
        self.assertEqual(result["time_basis"], "missing")
        self.assertTrue(any("bad header" in warning for warning in result["warnings"]))
        json.dumps(result, allow_nan=False)

    def test_extended_iso_replaces_saturated_short_and_reports_source(self):
        result = self.metadata(nested={34855: 65535, 34864: 3, 34867: 102400})
        self.assertEqual(result["iso"], 102400)
        self.assertEqual(result["iso_source"], "ISOSpeed")
        self.assertTrue(any("saturation marker" in text for text in result["warnings"]))
        result = self.metadata(nested={34867: 102400})
        self.assertEqual((result["iso"], result["iso_source"]), (102400, "ISOSpeed"))
        # The ordinary short parameter remains authoritative when not saturated.
        result = self.metadata(nested={34855: 400, 34867: 1600})
        self.assertEqual((result["iso"], result["iso_source"]), (400, "PhotographicSensitivity"))

    def test_saturated_iso_without_valid_extension_never_uses_sos_or_rei(self):
        for extended in (None, 0, -1, 1.5, float("nan"), float("inf"), True, 4294967296, (100, 200)):
            with self.subTest(extended=extended):
                nested = {34855: 65535, 34864: 7, 34865: 204800, 34866: 51200}
                if extended is not None:
                    nested[34867] = extended
                result = self.metadata(nested=nested)
                self.assertIsNone(result["iso"])
                self.assertIsNone(result["iso_source"])
                self.assertTrue(any("65535" in text for text in result["warnings"]))
                json.dumps(result, allow_nan=False)

    def test_true_nested_ifd_extended_iso_is_header_only(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "high-iso.tif"
            Image.new("L", (12, 14), 20).save(path, tiffinfo={34665: {
                36867: "2022:11:08 18:20:30", 34855: 65535,
                34864: 3, 34867: 102400,
            }})
            with patch("PIL.TiffImagePlugin.TiffImageFile.load", side_effect=AssertionError("pixel decode not allowed")):
                result = read_capture_metadata(path)
            self.assertEqual((result["iso"], result["iso_source"]), (102400, "ISOSpeed"))
            self.assertEqual(result["capture_time"], "2022-11-08T18:20:30")

    def test_utc_order_is_by_instant_and_duplicates_by_name(self):
        data = {"a": capture(3, mode="utc"), "z": capture(1, mode="utc"), "b": capture(1, mode="utc")}
        ordered, summary = order_captures(data)
        self.assertEqual(ordered, ["b", "z", "a"])
        self.assertEqual(summary["mode"], "utc")
        self.assertEqual(summary["counts"]["utc"], 3)
        self.assertTrue(any("Duplicate" in warning for warning in summary["warnings"]))

    def test_fractional_order_retains_precision_beyond_microseconds(self):
        data = {"a": capture(), "z": capture()}
        data["a"]["capture_time"] += ".123456789"
        data["z"]["capture_time"] += ".123456788"
        self.assertEqual(order_captures(data)[0], ["z", "a"])

    def test_local_order_and_whole_batch_fallback(self):
        data = {"a": capture(10), "z": capture(0)}
        ordered, summary = order_captures(data)
        self.assertEqual((ordered, summary["mode"]), (["z", "a"], "camera-local"))
        for bad in ({"time_basis": "missing"}, {"time_basis": "invalid"}, capture(0, mode="utc"),
                    capture(0, camera=("Other", "Model")), capture(0, camera=(None, None))):
            with self.subTest(bad=bad):
                data["z"] = bad
                ordered, summary = order_captures(data)
                self.assertEqual((ordered, summary["mode"]), (["a", "z"], "filename"))
        data = {"z": capture(0, camera=(None, None)), "a": capture(10, camera=(None, None))}
        self.assertEqual(order_captures(data)[1]["mode"], "camera-local")
        self.assertTrue(any("cannot be verified" in text for text in order_captures(data)[1]["warnings"]))


class ExposureGroupingTests(unittest.TestCase):
    def groups(self, data, **kwargs):
        ordered, summary = order_captures(data)
        return group_exposures(ordered, data, summary, **kwargs)

    def test_fixed_start_window_is_not_chain_of_close_pairs(self):
        data = {"a": capture(0), "b": capture(20, .1), "c": capture(40, 1), "d": capture(50, .1)}
        groups = self.groups(data)
        self.assertEqual([group["files"] for group in groups], [["a", "b"], ["c", "d"]])
        self.assertEqual([group["span_seconds"] for group in groups], [20., 10.])
        self.assertEqual(groups[0]["id"], "hdr-candidate-0001")
        self.assertEqual(groups[1]["id"], "hdr-candidate-0002")

    def test_exact_window_boundary_is_inclusive(self):
        groups = self.groups({"a": capture(0), "b": capture(30, .1), "c": capture(30.001, 1)})
        self.assertEqual(groups[0]["files"], ["a", "b"])
        self.assertEqual(groups[0]["span_seconds"], 30.)

    def test_identical_settings_are_not_hdr_group_and_missing_aperture_is_not_change(self):
        self.assertEqual(self.groups({"a": capture(0), "b": capture(1)}), [])
        self.assertEqual(self.groups({"a": capture(0), "b": capture(1, aperture=None)}), [])
        groups = self.groups({"a": capture(0), "b": capture(1, aperture=4)})
        self.assertEqual(groups[0]["bracketing_basis"], ["aperture"])

    def test_iso_and_shutter_are_kept_separate_not_equalized_photon_counts(self):
        groups = self.groups({"a": capture(0, .01, 100), "b": capture(1, .02, 50)})
        self.assertEqual(groups[0]["bracketing_basis"], ["shutter", "iso"])
        self.assertTrue(any("collected light" in text for text in groups[0]["warnings"]))
        settings = groups[0]["exposure_settings"]
        self.assertAlmostEqual(settings[0]["iso_normalized_ev100"], settings[1]["iso_normalized_ev100"])
        self.assertAlmostEqual(settings[0]["exposure_ev"] - settings[1]["exposure_ev"], 1.)

    def test_missing_aperture_yields_no_ev_and_limited_confidence(self):
        groups = self.groups({"a": capture(0, aperture=None), "b": capture(1, .1, aperture=None)})
        self.assertEqual(groups[0]["confidence"], "limited-metadata-candidate")
        for setting in groups[0]["exposure_settings"]:
            self.assertIsNone(setting["exposure_ev"])
            self.assertIsNone(setting["iso_normalized_ev100"])
        json.dumps(groups, allow_nan=False)

    def test_invalid_shutter_or_iso_breaks_group_instead_of_bridging_unknown(self):
        for field in ("exposure_seconds", "iso"):
            data = {"a": capture(0), "b": capture(1, .1), "c": capture(2, .2), "d": capture(3, .5)}
            data["b"][field] = None
            self.assertEqual([group["files"] for group in self.groups(data)], [["c", "d"]])
            data["b"][field] = float("nan")
            self.assertEqual([group["files"] for group in self.groups(data)], [["c", "d"]])

    def test_different_camera_utc_clocks_split_groups_and_filename_mode_never_groups(self):
        data = {"a": capture(0, mode="utc"), "b": capture(1, .1, mode="utc"),
                "c": capture(2, .2, mode="utc", camera=("Other", "Model")),
                "d": capture(3, .5, mode="utc", camera=("Other", "Model"))}
        self.assertEqual([group["files"] for group in self.groups(data)], [["a", "b"], ["c", "d"]])
        self.assertEqual(group_exposures(list(data), data, {"mode": "filename"}), [])

    def test_tiny_positive_values_remain_finite_without_iso_division_underflow(self):
        groups = self.groups({"a": capture(0, 1e-300, 1e-323, 1e-100), "b": capture(1, 1e-299, 1e-323, 1e-100)})
        self.assertTrue(math.isfinite(groups[0]["exposure_settings"][0]["iso_normalized_ev100"]))
        json.dumps(groups, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
