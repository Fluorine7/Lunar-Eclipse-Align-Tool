# utils_common.py
import os, sys, platform, gc
import numpy as np
import cv2
from PIL import Image
import tkinter as tk

from app_version import VERSION

# ----------------- 系统/常量 -----------------
SYSTEM = platform.system()
IS_WINDOWS = SYSTEM == "Windows"
IS_MACOS = SYSTEM == "Darwin"
IS_LINUX = SYSTEM == "Linux"

DEFAULT_DEBUG_MODE = False
DEFAULT_DEBUG_IMAGE_PATH = ""
SUPPORTED_EXTS = {'.tif', '.tiff', '.bmp', '.png', '.jpg', '.jpeg'}

# 根据系统设置默认字体
if IS_WINDOWS:
    DEFAULT_FONT = ("Microsoft YaHei", 9)
    UI_FONT = ("Microsoft YaHei", 9)
elif IS_MACOS:
    DEFAULT_FONT = ("SF Pro Display", 13)
    UI_FONT = ("SF Pro Display", 13)
else:
    DEFAULT_FONT = ("DejaVu Sans", 9)
    UI_FONT = ("DejaVu Sans", 9)

# 内存管理
MAX_IMAGES_IN_MEMORY = 10
MEMORY_THRESHOLD_MB = 500

def get_memory_usage_mb():
    try:
        import psutil
        process = psutil.Process(os.getpid())
        return process.memory_info().rss / 1024 / 1024
    except ImportError:
        return 0.0

def force_garbage_collection():
    gc.collect()

class MemoryManager:
    def __init__(self, threshold_mb=MEMORY_THRESHOLD_MB):
        self.threshold_mb = threshold_mb
        self.image_cache = {}
        self.access_order = []
    def should_clear_memory(self):
        return get_memory_usage_mb() > self.threshold_mb or len(self.image_cache) > MAX_IMAGES_IN_MEMORY
    def clear_old_images(self, keep_count=5):
        if len(self.access_order) > keep_count:
            to_remove = self.access_order[:-keep_count]
            for key in to_remove:
                if key in self.image_cache:
                    del self.image_cache[key]
                self.access_order.remove(key)
        force_garbage_collection()

# 路径/I-O
def normalize_path(path):
    if not path:
        return path
    path = path.replace('\\', os.sep).replace('/', os.sep)
    return os.path.normpath(path)

def ensure_dir_exists(dir_path):
    try:
        dir_path = normalize_path(dir_path)
        if not os.path.exists(dir_path):
            os.makedirs(dir_path, exist_ok=True)
        return True
    except Exception as e:
        print(f"创建目录失败: {e}")
        return False

def safe_join(*paths):
    return normalize_path(os.path.join(*paths))

def imread_unicode(path, flags=cv2.IMREAD_UNCHANGED):
    try:
        path = normalize_path(path)
        if not IS_WINDOWS or path.isascii():
            img = cv2.imread(path, flags)
            if img is not None:
                return img
        try:
            data = np.fromfile(path, dtype=np.uint8)
            img = cv2.imdecode(data, flags)
            if img is not None:
                return img
        except Exception:
            pass
        return cv2.imread(path, flags)
    except Exception as e:
        print(f"图像读取失败 {path}: {e}")
        return None

def imwrite_unicode(path, image):
    try:
        path = normalize_path(path)
        parent_dir = os.path.dirname(path)
        if not ensure_dir_exists(parent_dir):
            return False
        ext = os.path.splitext(path)[1].lower() or ".tif"
        if not IS_WINDOWS or path.isascii():
            if ext in (".tif", ".tiff"):
                params = [cv2.IMWRITE_TIFF_COMPRESSION, 1]
                return cv2.imwrite(path, image, params)
            return cv2.imwrite(path, image)
        else:
            if ext in (".tif", ".tiff"):
                params = [cv2.IMWRITE_TIFF_COMPRESSION, 1]
                ok, buf = cv2.imencode(".tif", image, params)
            else:
                ok, buf = cv2.imencode(ext, image)
            if ok:
                buf.tofile(path)
                return True
            return False
    except Exception as e:
        print(f"图像保存失败 {path}: {e}")
        return False

_CAPTURE_ROOT_TAGS = {271: "Make", 272: "Model", 306: "DateTime"}
_CAPTURE_EXIF_TAGS = {
    33434: ("ExposureTime", 5), 33437: ("FNumber", 5),
    34855: ("ISOSpeedRatings", 3), 34864: ("SensitivityType", 3),
    34865: ("StandardOutputSensitivity", 4),
    34866: ("RecommendedExposureIndex", 4), 34867: ("ISOSpeed", 4),
    36867: ("DateTimeOriginal", 2), 36868: ("DateTimeDigitized", 2),
    36880: ("OffsetTime", 2), 36881: ("OffsetTimeOriginal", 2),
    36882: ("OffsetTimeDigitized", 2),
    37380: ("ExposureBiasValue", 10), 37386: ("FocalLength", 5),
    37520: ("SubSecTime", 2), 37521: ("SubSecTimeOriginal", 2),
    37522: ("SubSecTimeDigitized", 2),
    42035: ("LensMake", 2), 42036: ("LensModel", 2),
}


def _capture_tag_value(value, kind):
    """Validate the small portable EXIF subset; never retain source offsets."""
    import math
    from fractions import Fraction
    from PIL.TiffImagePlugin import IFDRational
    if kind == 2:
        if not isinstance(value, str):
            raise ValueError("not an EXIF text value")
        value = value.rstrip("\x00")
        if not value or len(value) > 4096 or "\x00" in value:
            raise ValueError("invalid EXIF text")
        value.encode("ascii")
        return value
    if kind in (3, 4):
        values = value if isinstance(value, (tuple, list)) else (value,)
        limit = 65535 if kind == 3 else 4294967295
        if not values or len(values) > 16:
            raise ValueError("invalid EXIF integer count")
        result = []
        for item in values:
            integer = int(item)
            if integer != item or not 0 <= integer <= limit:
                raise ValueError("invalid EXIF integer")
            result.append(integer)
        return result[0] if len(result) == 1 else tuple(result)
    if isinstance(value, (tuple, list)) and len(value) == 2:
        number = Fraction(value[0], value[1])
    elif hasattr(value, "numerator") and hasattr(value, "denominator"):
        number = Fraction(value.numerator, value.denominator)
    else:
        if not math.isfinite(float(value)):
            raise ValueError("non-finite EXIF rational")
        number = Fraction(str(value)).limit_denominator(1000000)
    limit = 2147483647 if kind == 10 else 4294967295
    if (not math.isfinite(float(number)) or abs(number.numerator) > limit
            or number.denominator > limit or (kind == 5 and number <= 0)):
        raise ValueError("invalid EXIF rational")
    return IFDRational(number.numerator, number.denominator)


def _read_capture_metadata(src_path, diagnostics):
    root, capture, icc = {}, {}, None
    try:
        with Image.open(src_path) as source:
            # TIFF commonly has a real ExifIFD but no info['exif'] byte blob.
            exif = source.getexif()
            nested = {}
            if 34665 in exif:
                try:
                    nested = exif.get_ifd(34665)
                    if not nested:
                        diagnostics["warnings"].append("Source ExifIFD empty or unreadable")
                except Exception as error:
                    diagnostics["warnings"].append("Source ExifIFD unreadable: " + str(error))
            for tag, name in _CAPTURE_ROOT_TAGS.items():
                if tag in exif:
                    try:
                        root[tag] = _capture_tag_value(exif[tag], 2)
                    except Exception:
                        diagnostics["warnings"].append("Invalid source tag: " + name)
            for tag, (name, kind) in _CAPTURE_EXIF_TAGS.items():
                # Some encoders put capture tags incorrectly in IFD0. Read them
                # there as a compatibility fallback, but always write ExifIFD.
                value = nested.get(tag, exif.get(tag))
                if value is not None:
                    try:
                        capture[tag] = _capture_tag_value(value, kind)
                    except Exception:
                        diagnostics["warnings"].append("Invalid source tag: " + name)
            profile = source.info.get("icc_profile")
            if profile is not None:
                if isinstance(profile, bytes) and len(profile) <= 64 * 1024 * 1024:
                    icc = profile
                else:
                    diagnostics["warnings"].append("Invalid source ICC profile")
    except Exception as error:
        diagnostics["warnings"].append("Source metadata unreadable: " + str(error))
    return root, capture, icc


def _append_tiff_exif_ifd(path, capture):
    """Append a genuine ExifIFD without re-encoding TIFF image samples.

    tifffile deliberately filters ExifTag from extratags. Pillow's public IFD
    serializer handles the nested values and absolute offsets. A new IFD0
    retains the writer's existing strip/ICC offsets verbatim (not source-image
    offsets), and the header pointer is switched only after both new IFDs exist.
    This function is limited to the single-page TIFFs produced by this writer.
    """
    import struct
    from PIL.TiffImagePlugin import ImageFileDirectory_v2
    with open(path, "r+b") as stream:
        header = stream.read(16)
        order = "<" if header[:2] == b"II" else ">" if header[:2] == b"MM" else None
        if order is None:
            raise ValueError("Invalid TIFF byte order")
        magic = struct.unpack(order + "H", header[2:4])[0]
        if magic == 42:
            pointer_pos, offset_fmt, count_fmt, entry_fmt = 4, "I", "H", "HHI4s"
            entry_size, header_size, exif_type = 12, 8, 4
        elif magic == 43 and struct.unpack(order + "HH", header[4:8]) == (8, 0):
            pointer_pos, offset_fmt, count_fmt, entry_fmt = 8, "Q", "Q", "HHQ8s"
            entry_size, header_size, exif_type = 20, 16, 18
        else:
            raise ValueError("Unsupported TIFF header")
        offset_size, count_size = struct.calcsize(offset_fmt), struct.calcsize(count_fmt)
        original_ifd = struct.unpack(order + offset_fmt,
                                     header[pointer_pos:pointer_pos + offset_size])[0]
        stream.seek(original_ifd)
        count_data = stream.read(count_size)
        if len(count_data) != count_size:
            raise ValueError("Truncated TIFF directory")
        count = struct.unpack(order + count_fmt, count_data)[0]
        if not 1 <= count <= 4096:
            raise ValueError("Invalid TIFF directory size")
        entries = [stream.read(entry_size) for _ in range(count)]
        next_data = stream.read(offset_size)
        if (any(len(entry) != entry_size for entry in entries)
                or len(next_data) != offset_size
                or struct.unpack(order + offset_fmt, next_data)[0] != 0):
            raise ValueError("Only complete single-page TIFF is supported")
        if any(struct.unpack(order + "H", entry[:2])[0] == 34665 for entry in entries):
            raise ValueError("TIFF already has an ExifIFD")
        stream.seek(0, os.SEEK_END)
        if stream.tell() % 2:
            stream.write(b"\x00")
        exif_offset = stream.tell()
        directory = ImageFileDirectory_v2(ifh=header[:header_size], group=34665)
        for tag, value in capture.items():
            directory[tag] = value
            directory.tagtype[tag] = _CAPTURE_EXIF_TAGS[tag][1]
        exif_payload = directory.tobytes(offset=exif_offset)
        root_offset = exif_offset + len(exif_payload)
        if root_offset % 2:
            exif_payload += b"\x00"
            root_offset += 1
        if magic == 42 and root_offset + (count + 1) * entry_size + 6 >= 2**32:
            raise ValueError("EXIF exceeds classic TIFF offset range")
        entries.append(struct.pack(order + entry_fmt, 34665, exif_type, 1,
                                   struct.pack(order + offset_fmt, exif_offset)))
        entries.sort(key=lambda entry: struct.unpack(order + "H", entry[:2])[0])
        root_payload = (struct.pack(order + count_fmt, len(entries))
                        + b"".join(entries) + struct.pack(order + offset_fmt, 0))
        stream.write(exif_payload)
        stream.write(root_payload)
        stream.flush()
        stream.seek(pointer_pos)
        stream.write(struct.pack(order + offset_fmt, root_offset))


def imwrite_with_exif(src_path, dst_path, img_bgr, *, diagnostics=None):
    """Save pixels and a portable capture EXIF/ICC subset, returning bool.

    diagnostics optionally receives preservation status; absent/invalid capture
    fields are never invented. GPS, MakerNotes, thumbnails and unknown metadata
    are deliberately not copied. Orientation is normalized to 1. TIFF uses
    tifffile for every sample type, avoiding Pillow's RGB uint16 conversion.
    """
    from PIL import ExifTags
    result = {"status": "absent", "preserved_tags": [], "icc_preserved": False,
              "orientation": None, "warnings": [], "image_saved": False}
    if diagnostics is not None:
        diagnostics.clear()
        diagnostics.update(result)
        result = diagnostics
    dst_path = normalize_path(dst_path)
    ext = os.path.splitext(dst_path)[1].lower()
    if not ensure_dir_exists(os.path.dirname(dst_path)):
        result["status"] = "failed"
        result["warnings"].append("Output directory unavailable")
        return False
    if ext not in (".jpg", ".jpeg", ".tif", ".tiff"):
        result["status"] = "unsupported"
        result["image_saved"] = imwrite_unicode(dst_path, img_bgr)
        return result["image_saved"]
    root, capture, icc = _read_capture_metadata(src_path, result)
    try:
        if img_bgr.ndim == 3 and img_bgr.shape[2] in (3, 4):
            channels = [2, 1, 0] + ([3] if img_bgr.shape[2] == 4 else [])
            output, photometric = np.ascontiguousarray(img_bgr[:, :, channels]), "rgb"
        elif img_bgr.ndim == 2:
            output, photometric = img_bgr, "minisblack"
        elif img_bgr.ndim == 3 and img_bgr.shape[2] == 1:
            output, photometric = img_bgr[:, :, 0], "minisblack"
        else:
            raise ValueError("Unsupported image channel layout")
        if ext in (".tif", ".tiff"):
            import tifffile
            tags = [(274, "H", 1, 1, False)]
            tags += [(tag, "s", 0, value, False) for tag, value in root.items()]
            if icc:
                tags.append((34675, "B", len(icc), icc, False))
            tifffile.imwrite(dst_path, output, byteorder="<", photometric=photometric,
                             compression=None, metadata=None, software=False,
                             extratags=tags)
            result["image_saved"] = True
            if capture:
                try:
                    _append_tiff_exif_ifd(dst_path, capture)
                except Exception as error:
                    result["warnings"].append("Capture EXIF write failed: " + str(error))
                    capture = {}
        else:
            # JPEG cannot represent uint16 or alpha: reject instead of silently
            # reducing sample precision or discarding an input alpha channel.
            if output.dtype != np.uint8 or (output.ndim == 3 and output.shape[2] == 4):
                result["status"] = "failed"
                result["warnings"].append("JPEG requires uint8 grayscale or RGB pixels")
                return False
            exif = Image.Exif()
            exif[274] = 1
            for tag, value in root.items():
                exif[tag] = value
            if capture:
                exif[34665] = capture
            image = Image.fromarray(output)
            kwargs = {"quality": 95, "exif": exif.tobytes()}
            if icc:
                kwargs["icc_profile"] = icc
            image.save(dst_path, **kwargs)
            result["image_saved"] = True
        result["preserved_tags"] = [ExifTags.TAGS.get(tag, str(tag))
                                    for tag in sorted(set(root) | set(capture))]
        result["icc_preserved"] = bool(icc)
        result["orientation"] = 1
        result["status"] = ("partial" if result["warnings"] else
                            "preserved" if root or capture or icc else "absent")
        return True
    except Exception as error:
        result["warnings"].append("Metadata-capable writer failed: " + str(error))
        # Keep source image processing alive, but make metadata loss explicit.
        result["status"] = "failed"
        result["preserved_tags"] = []
        result["icc_preserved"] = False
        result["image_saved"] = imwrite_unicode(dst_path, img_bgr)
        return result["image_saved"]

def to_display_rgb(img):
    if img is None:
        return None
    try:
        img_float = img.astype(np.float32)
        img_u8 = cv2.normalize(img_float, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
        if img_u8.ndim == 2:
            return cv2.cvtColor(img_u8, cv2.COLOR_GRAY2RGB)
        elif img_u8.shape[2] == 4:
            return cv2.cvtColor(img_u8, cv2.COLOR_BGRA2RGB)
        elif img_u8.shape[2] == 3:
            return cv2.cvtColor(img_u8, cv2.COLOR_BGR2RGB)
        else:
            return cv2.cvtColor(img_u8[:,:,:3], cv2.COLOR_BGR2RGB)
    except Exception as e:
        print(f"图像转换失败: {e}")
        return None

# 统一日志
def log(msg, log_box=None):
    if log_box:
        try:
            log_box.master.after(0, lambda: (
                log_box.config(state="normal"),
                log_box.insert(tk.END, str(msg) + "\n"),
                log_box.see(tk.END),
                log_box.config(state="disabled")
            ))
        except Exception:
            pass
    if msg:
        print(msg)
