"""Header-only capture metadata and conservative, non-geometric time grouping.

Only DateTimeOriginal is a capture clock. Export dates, filesystem timestamps,
GPS and camera serial numbers are deliberately neither read nor substituted.
The helpers in this module never consume positions or alignment results.
"""
from datetime import datetime, timedelta, timezone
from decimal import Decimal
import math
import re

from PIL import Image


_EXIF_IFD = 34665
_TAGS = {
    "date": 36867, "subsecond": 37521, "offset": 36881,
    "exposure_seconds": 33434, "iso": 34855, "iso_speed": 34867, "f_number": 33437,
    "focal_length_mm": 37386, "camera_make": 271, "camera_model": 272,
}
_DATE_RE = re.compile(r"[0-9]{4}:[0-9]{2}:[0-9]{2} [0-9]{2}:[0-9]{2}:[0-9]{2}\Z")
_OFFSET_RE = re.compile(r"([+-])([0-9]{2}):([0-9]{2})\Z")
_ISO_RE = re.compile(
    r"([0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2})"
    r"(?:\.([0-9]+))?([+-][0-9]{2}:[0-9]{2})?\Z"
)


def _text(value):
    if isinstance(value, bytes):
        value = value.decode("ascii", errors="strict")
    if not isinstance(value, str):
        raise ValueError("expected EXIF text")
    # EXIF ASCII includes a terminating NUL; do not accept embedded NULs.
    value = value.rstrip("\x00").strip()
    if "\x00" in value:
        raise ValueError("embedded NUL in EXIF text")
    return value


def _positive_number(value, rational=False):
    """Pillow IFDRational, scalar and legacy rational pairs, never NaN/inf."""
    if isinstance(value, bool):
        raise ValueError("boolean is not a numeric setting")
    if isinstance(value, (tuple, list)):
        if len(value) == 1:
            return _positive_number(value[0], rational=rational)
        if rational and len(value) == 2:
            numerator = _positive_number(value[0])
            denominator = _positive_number(value[1])
            value = numerator / denominator
        else:
            raise ValueError("ambiguous multi-value setting")
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ValueError("must be finite and positive")
    return int(number) if number.is_integer() else number


def _offset(value):
    """Validate the EXIF +/-HH:MM UTC offset without using host timezone."""
    value = _text(value)
    match = _OFFSET_RE.fullmatch(value)
    if not match:
        raise ValueError("expected +/-HH:MM")
    sign, hours, minutes = match.groups()
    hours, minutes = int(hours), int(minutes)
    if hours > 23 or minutes > 59:
        raise ValueError("UTC offset must be less than 24 hours")
    delta = timedelta(hours=hours, minutes=minutes)
    if sign == "-":
        delta = -delta
    return value, timezone(delta)


def _read_iso(tags, result):
    """Resolve the SHORT saturation marker using only the named ISO-speed tag.

    CIPA DC-008: PhotographicSensitivity (34855) saturates at 65535;
    ISOSpeed (34867) is a LONG. StandardOutputSensitivity and
    RecommendedExposureIndex describe different ISO 12232 parameters and
    are intentionally not silently substituted for ISO speed here.
    """
    raw = tags.get(_TAGS["iso"])
    photographic = None
    if raw is not None:
        try:
            photographic = _positive_number(raw)
            if not isinstance(photographic, int) or photographic > 65535:
                raise ValueError("PhotographicSensitivity must be a positive SHORT integer")
        except (TypeError, ValueError, OverflowError, ZeroDivisionError) as exc:
            result["warnings"].append("Invalid iso: " + str(exc))
            photographic = None
    if photographic is not None and photographic != 65535:
        result["iso"] = photographic
        result["iso_source"] = "PhotographicSensitivity"
        return

    extended = tags.get(_TAGS["iso_speed"])
    if extended is not None:
        try:
            iso_speed = _positive_number(extended)
            if not isinstance(iso_speed, int) or iso_speed > 4294967295:
                raise ValueError("ISOSpeed must be a positive LONG integer")
            result["iso"] = iso_speed
            result["iso_source"] = "ISOSpeed"
            if photographic == 65535:
                result["warnings"].append(
                    "PhotographicSensitivity=65535 is a saturation marker; ISO was read from ISOSpeed."
                )
            return
        except (TypeError, ValueError, OverflowError, ZeroDivisionError) as exc:
            result["warnings"].append("Invalid ISOSpeed: " + str(exc))
    if photographic == 65535:
        result["warnings"].append(
            "PhotographicSensitivity=65535 is a saturation marker, not a known ISO value; no valid ISOSpeed extension is available."
        )


def _iso_datetime(base, fraction="", suffix=""):
    return base.replace(tzinfo=None).isoformat(timespec="seconds") + (
        "." + fraction if fraction else ""
    ) + suffix


def _read_time(tags, result):
    raw_date = tags.get(_TAGS["date"])
    if raw_date is None:
        result["warnings"].append(
            "DateTimeOriginal is missing; export dates and file timestamps are not capture times."
        )
        return
    result["time_source"] = "DateTimeOriginal"
    try:
        date_text = _text(raw_date)
        if not _DATE_RE.fullmatch(date_text):
            raise ValueError("expected YYYY:MM:DD HH:MM:SS")
        base = datetime.strptime(date_text, "%Y:%m:%d %H:%M:%S")
    except (TypeError, ValueError, UnicodeError, OverflowError) as exc:
        result["time_basis"] = "invalid"
        result["warnings"].append("Invalid DateTimeOriginal: " + str(exc))
        return

    fraction = ""
    raw_subsecond = tags.get(_TAGS["subsecond"])
    if raw_subsecond is not None:
        try:
            fraction = _text(raw_subsecond)
            if not re.fullmatch(r"[0-9]+", fraction):
                raise ValueError("expected digits only")
        except (TypeError, ValueError, UnicodeError) as exc:
            result["capture_time"] = _iso_datetime(base)
            result["time_basis"] = "invalid"
            result["warnings"].append("Invalid SubsecTimeOriginal: " + str(exc))
            return

    result["capture_time"] = _iso_datetime(base, fraction)
    raw_offset = tags.get(_TAGS["offset"])
    if raw_offset is None:
        result["time_basis"] = "camera-local"
        result["warnings"].append(
            "OffsetTimeOriginal is missing; capture time is an unverified camera-local clock, not UTC."
        )
        return
    try:
        offset_text, tz = _offset(raw_offset)
        utc = base.replace(tzinfo=tz).astimezone(timezone.utc)
    except (TypeError, ValueError, UnicodeError, OverflowError) as exc:
        result["time_basis"] = "invalid"
        result["warnings"].append("Invalid OffsetTimeOriginal: " + str(exc))
        return
    result["capture_time"] = _iso_datetime(base, fraction, offset_text)
    result["capture_time_utc"] = _iso_datetime(utc, fraction, "+00:00")
    result["time_basis"] = "utc"


def read_capture_metadata(path):
    """Return JSON-safe settings without decoding pixels; malformed EXIF is soft failure.

    get_ifd(34665) is essential for TIFFs whose capture tags live in the real
    ExifIFD rather than the top-level TIFF directory. No GPS/MakerNote is read.
    All subsecond digits are retained; no host timezone or mtime is assumed.
    """
    result = {
        "capture_time": None, "capture_time_utc": None,
        "time_basis": "missing", "time_source": None,
        "exposure_seconds": None, "iso": None, "iso_source": None, "f_number": None,
        "focal_length_mm": None, "camera_make": None, "camera_model": None,
        "width": None, "height": None, "warnings": [],
    }
    tags = {}
    try:
        with Image.open(path) as image:
            result["width"], result["height"] = map(int, image.size)
            exif = image.getexif()
            # Restrict reads to the named public capture fields. In particular,
            # never materialize GPS, MakerNote, serial-number or thumbnail IFDs.
            tags = {tag: exif.get(tag) for tag in _TAGS.values() if tag in exif}
            try:
                nested = exif.get_ifd(_EXIF_IFD)
                tags.update({tag: nested[tag] for tag in _TAGS.values() if tag in nested})
            except Exception as exc:
                result["warnings"].append("Could not read ExifIFD: " + str(exc))
    except Exception as exc:
        result["warnings"].append("Could not read image metadata: " + str(exc))

    _read_time(tags, result)
    for field in ("camera_make", "camera_model"):
        raw = tags.get(_TAGS[field])
        if raw is not None:
            try:
                result[field] = _text(raw) or None
            except (TypeError, ValueError, UnicodeError) as exc:
                result["warnings"].append("Invalid " + field + ": " + str(exc))
    _read_iso(tags, result)
    for field in ("exposure_seconds", "f_number", "focal_length_mm"):
        raw = tags.get(_TAGS[field])
        if raw is not None:
            try:
                result[field] = _positive_number(raw, rational=True)
            except (TypeError, ValueError, OverflowError, ZeroDivisionError) as exc:
                result["warnings"].append("Invalid " + field + ": " + str(exc))
    return result


def _camera_identity(metadata):
    return tuple(str(metadata.get(key) or "").strip().casefold()
                 for key in ("camera_make", "camera_model"))


def _time_point(metadata, mode):
    """Exact fractional-second sort key; datetime alone truncates after 6 digits."""
    if metadata.get("time_basis") != mode:
        raise ValueError("incompatible clock basis")
    text = metadata.get("capture_time_utc" if mode == "utc" else "capture_time")
    if not isinstance(text, str):
        raise ValueError("capture timestamp missing")
    match = _ISO_RE.fullmatch(text)
    if not match:
        raise ValueError("invalid capture timestamp")
    base_text, digits, suffix = match.groups()
    base = datetime.fromisoformat(base_text)
    if mode == "utc":
        if suffix != "+00:00":
            raise ValueError("UTC timestamp must include +00:00")
    elif suffix is not None:
        raise ValueError("local camera clock unexpectedly includes UTC offset")
    fraction = Decimal("0." + digits) if digits else Decimal(0)
    return base, fraction


def order_captures(metadata_by_filename):
    """Sort only a complete, comparable clock set; otherwise use filenames for all."""
    filenames = sorted(metadata_by_filename)
    counts = {"total": len(filenames), "utc": 0, "camera-local": 0, "missing": 0, "invalid": 0}
    for metadata in metadata_by_filename.values():
        basis = metadata.get("time_basis", "missing")
        counts[basis if basis in counts and basis != "total" else "invalid"] += 1
    summary = {"mode": "filename", "counts": counts, "warnings": []}
    if not filenames:
        return filenames, summary
    mode = None
    if counts["utc"] == len(filenames):
        mode = "utc"
    elif counts["camera-local"] == len(filenames):
        identities = {_camera_identity(metadata_by_filename[name]) for name in filenames}
        if len(identities) == 1:
            mode = "camera-local"
            summary["warnings"].append(
                "Sorted by camera-local DateTimeOriginal; timezone and camera-clock accuracy are unknown."
            )
            if identities == {("", "")}:
                summary["warnings"].append(
                    "Camera make/model are missing for all files; a shared camera clock cannot be verified."
                )
        else:
            summary["warnings"].append(
                "Camera-local clocks have different or mixed known/unknown camera identities; using filenames for the whole batch."
            )
    else:
        summary["warnings"].append(
            "Capture times are incomplete, invalid or mix UTC and local clocks; using filenames for the whole batch."
        )
    if mode is None:
        return filenames, summary
    try:
        points = {name: _time_point(metadata_by_filename[name], mode) for name in filenames}
    except (ValueError, TypeError, OverflowError):
        summary["warnings"].append(
            "A capture timestamp cannot be validated; using filenames for the whole batch."
        )
        return filenames, summary
    summary["mode"] = mode
    if len(set(points.values())) < len(points):
        summary["warnings"].append(
            "Duplicate recorded capture timestamps are ordered by filename; their true capture order is unknown."
        )
    if mode == "utc":
        summary["warnings"].append("UTC offsets are known; camera-clock synchronization has not been verified.")
    return sorted(filenames, key=lambda name: (points[name], name)), summary


def _elapsed(first, last):
    seconds = last[0] - first[0]
    return Decimal(seconds.days * 86400 + seconds.seconds) + last[1] - first[1]


def group_exposures(ordered_filenames, metadata_by_filename, ordering_summary, window_seconds=30):
    """Fixed-start-window HDR candidates, not inferred eclipse phases or alignment hints.

    A bad shutter/ISO setting breaks a run. Missing aperture is explicitly
    allowed as limited metadata, but no EV is invented. ISO-only differences
    are labelled: changing sensor gain does not collect more photons.
    """
    window = _positive_number(window_seconds)
    mode = ordering_summary.get("mode")
    if mode not in ("utc", "camera-local"):
        return []
    groups, run = [], []

    def finish():
        if len(run) < 2:
            return
        settings = [entry[3] for entry in run]
        shutter_iso = {(item["exposure_seconds"], item["iso"]) for item in settings}
        apertures = {item["f_number"] for item in settings if item["f_number"] is not None}
        if len(shutter_iso) == 1 and len(apertures) < 2:
            return
        warnings = ["Fixed time-window HDR candidate only; no automatic merge or eclipse-stage inference."]
        if mode == "camera-local":
            warnings.append("Camera-local time has unknown timezone and unverified clock accuracy.")
        if run[0][2] == ("", ""):
            warnings.append("Camera identity is missing; a common camera clock and imaging setup cannot be verified.")
        missing_aperture = any(item["f_number"] is None for item in settings)
        if missing_aperture:
            warnings.append("Aperture is missing or invalid in some files; their exposure EV and ISO-normalized EV100 cannot be calculated.")
        iso_changes = len({item["iso"] for item in settings}) > 1
        if iso_changes:
            warnings.append("ISO changes are sensor-gain changes, not equivalent changes in collected light.")
        duplicate_times = len({entry[1] for entry in run}) < len(run)
        if duplicate_times:
            warnings.append("Duplicate timestamps do not establish the true capture order.")
        basis = []
        if len({item["exposure_seconds"] for item in settings}) > 1:
            basis.append("shutter")
        if iso_changes:
            basis.append("iso")
        if len(apertures) > 1:
            basis.append("aperture")
        field = "capture_time_utc" if mode == "utc" else "capture_time"
        groups.append({
            "id": f"hdr-candidate-{len(groups) + 1:04d}",
            "files": [entry[0] for entry in run],
            "start_time": metadata_by_filename[run[0][0]][field],
            "end_time": metadata_by_filename[run[-1][0]][field],
            "span_seconds": float(_elapsed(run[0][1], run[-1][1])),
            "window_seconds": window, "time_basis": mode,
            "exposure_settings": settings, "bracketing_basis": basis,
            "confidence": "limited-metadata-candidate" if (
                missing_aperture or mode == "camera-local" or duplicate_times
                or run[0][2] == ("", "")
            ) else "timestamp-based-candidate",
            "warnings": warnings,
        })

    for name in ordered_filenames:
        metadata = metadata_by_filename.get(name, {})
        try:
            point = _time_point(metadata, mode)
            shutter = _positive_number(metadata.get("exposure_seconds"))
            iso = _positive_number(metadata.get("iso"))
        except (ValueError, TypeError, OverflowError):
            finish()
            run = []
            continue
        camera = _camera_identity(metadata)
        try:
            aperture = _positive_number(metadata.get("f_number"))
        except (ValueError, TypeError, OverflowError):
            aperture = None
        if run and (camera != run[0][2] or _elapsed(run[-1][1], point) < 0
                    or _elapsed(run[0][1], point) > Decimal(str(window))):
            finish()
            run = []
        ev = math.log2(aperture) * 2 - math.log2(shutter) if aperture is not None else None
        setting = {
            "file": name, "exposure_seconds": shutter, "iso": iso, "f_number": aperture,
            "exposure_ev": ev,
            "iso_normalized_ev100": ev - math.log2(iso) + math.log2(100) if ev is not None else None,
        }
        run.append((name, point, camera, setting))
    finish()
    return groups
