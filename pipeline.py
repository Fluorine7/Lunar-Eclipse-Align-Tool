"""Bounded-memory batch alignment using independent per-image geometry."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import json
import math
import os
import time

import cv2
import numpy as np

from algorithms_independent import analyze_lunar_frame, validate_radius_bounds, SHAPE_REGULARIZATION
from algorithms_refine import TEXTURE_ALGORITHM, refine_alignment_multi_roi
from algorithms_rotation import estimate_rotation, prepare_rotation
from image_metadata import read_capture_metadata, order_captures, group_exposures
from utils_common import (
    log, normalize_path, ensure_dir_exists, safe_join, imread_unicode,
    imwrite_unicode, imwrite_with_exif, SUPPORTED_EXTS, VERSION,
)


def choose_analysis_workers(image_bytes, requested=None):
    """Small bounded pool; do not alter process-global OpenCV thread settings."""
    if requested is not None and (isinstance(requested, bool) or int(requested) != requested or not 1 <= requested <= 4):
        raise ValueError('分析并行数必须为 1–4，或留空自动选择。')
    try:
        import psutil
        available = psutil.virtual_memory().available
    except (ImportError, OSError):
        available = 1024 ** 3
    per_worker = max(256 * 1024 ** 2, int(image_bytes) * 10)
    memory_limit = max(1, int(max(0, available * .4 - image_bytes * 4) // per_worker))
    cpu_limit = max(1, (os.cpu_count() or 1) // 2)
    return max(1, min(int(requested) if requested is not None else 2, cpu_limit, memory_limit))


def _load_and_analyze(path, params, strong_denoise):
    start = time.perf_counter()
    image = imread_unicode(path, cv2.IMREAD_UNCHANGED)
    read_seconds = time.perf_counter() - start
    if image is None:
        raise ValueError('图像读取失败')
    analysis = analyze_lunar_frame(image, params, strong_denoise)
    analysis.timings['read'] = read_seconds
    return image, analysis


def iter_frame_analyses(paths, params, workers=1, strong_denoise=False):
    """At most workers in-flight frames; deliver results/errors in order.

    Workers receive their own path and common settings, never reference/other
    target geometry. Unlike Executor.map, the submission queue is bounded.
    """
    paths = iter(paths)
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix='lunar-analysis') as pool:
        pending = deque()
        for _ in range(workers):
            path = next(paths, None)
            if path is not None:
                pending.append((path, pool.submit(_load_and_analyze, path, params, strong_denoise)))
        while pending:
            path, future = pending.popleft()
            try:
                result, error = future.result(), None
            except Exception as exc:
                result, error = None, exc
            yield path, result, error
            following = next(paths, None)
            if following is not None:
                pending.append((following, pool.submit(_load_and_analyze, following, params, strong_denoise)))


def _report_value(value):
    if isinstance(value, dict):
        return {k: _report_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_report_value(v) for v in value]
    if isinstance(value, (float, np.floating)) and not np.isfinite(value):
        return None
    return value


def _capture_inventory(input_folder, filenames, log_box=None, progress_callback=None):
    """Read headers once; metadata never enters the geometry worker inputs."""
    started = time.perf_counter()
    metadata = {}
    for index, filename in enumerate(filenames, 1):
        metadata[filename] = read_capture_metadata(safe_join(input_folder, filename))
        if index == 1 or index % 100 == 0 or index == len(filenames):
            log(f'拍摄元数据检查 {index}/{len(filenames)}', log_box)
            if progress_callback:
                progress_callback(1 + int(7 * index / len(filenames)),
                                  f'拍摄元数据检查 {index}/{len(filenames)}')
    ordered, summary = order_captures(metadata)
    groups = group_exposures(ordered, metadata, summary)
    summary['scan_seconds'] = time.perf_counter() - started
    summary['exposure_group_window_seconds'] = 30
    summary['geometry_uses_time'] = False
    return ordered, metadata, summary, groups


def _write_frame(source, destination, image):
    """Keep pixel-write success separate from metadata preservation warnings."""
    diagnostics = {}
    ok = imwrite_with_exif(source, destination, image, diagnostics=diagnostics)
    return ok, diagnostics


def _write_reports(output_folder, report):
    # Reference output may finish first, but the report follows capture order.
    report['frames'].sort(key=lambda record: (record.get('order_index', 0), record['file']))
    path = safe_join(output_folder, 'alignment-report.json')
    with open(path + '.tmp', 'w', encoding='utf-8') as stream:
        json.dump(_report_value(report), stream, ensure_ascii=False, indent=2, allow_nan=False)
    os.replace(path + '.tmp', path)
    path = safe_join(output_folder, 'alignment-review.txt')
    with open(path + '.tmp', 'w', encoding='utf-8') as stream:
        stream.write('复查清单 / Review list\n不可靠帧已跳过，未写入本次对齐输出。\n')
        for record in report['frames']:
            if record['status'] != 'saved':
                capture = record.get('capture_metadata', {})
                stamp = capture.get('capture_time') or '拍摄时间未知'
                stream.write(f"{record['file']} [{stamp}]: {record['status']} — {record.get('reason', '')}\n")
        unrotated = _rotation_fallbacks(report)
        if unrotated:
            stream.write('\n以下图片已经保存，仅平移，未校正场旋。叠加前请复查方向。\n')
            for record in unrotated:
                stream.write(f"{record['file']} — {record['field_rotation']['reason']}\n")
    os.replace(path + '.tmp', path)
    path = safe_join(output_folder, 'capture-summary.txt')
    with open(path + '.tmp', 'w', encoding='utf-8') as stream:
        ordering = report.get('capture_order', {})
        stream.write('拍摄时间与曝光摘要 / Capture metadata summary\n')
        mode = ordering.get('mode', 'filename')
        description = {'utc': '原始 UTC 拍摄时刻', 'camera-local': '相机本地拍摄时刻（时区未知）',
                       'filename': '文件名（无法确定完整拍摄顺序）'}.get(mode, mode)
        stream.write(f'排序依据: {description}\n')
        stream.write('时间和曝光只用于组织素材，不参与圆心、半径、形状定位。\n')
        for warning in ordering.get('warnings', []):
            stream.write(f'注意: {warning}\n')
        stream.write('\n曝光组是固定起点 30 秒窗内的 HDR 候选，不是已确认包围曝光；不会自动合并。\n')
        groups = report.get('exposure_groups', [])
        if not groups:
            stream.write('未找到可确认时间顺序且曝光设置不同的候选组。\n')
        records = {record['file']: record for record in report['frames']}
        for group in groups:
            stream.write(f"\n{group['id']}: {group['start_time']} — {group['end_time']} "
                         f"({group['span_seconds']:.3f}s)\n")
            for warning in group.get('warnings', []):
                stream.write(f'  注意: {warning}\n')
            for filename in group['files']:
                record = records.get(filename, {})
                capture = record.get('capture_metadata', {})
                stream.write(f"  {filename}: {record.get('status', 'not-processed')}, "
                             f"曝光={capture.get('exposure_seconds')}s, ISO={capture.get('iso')}, "
                             f"光圈={capture.get('f_number')}\n")
        stream.write('\n逐帧顺序与拟合质量（只作复查，不按时间修正位置或形状）：\n')
        for record in report['frames']:
            capture = record.get('capture_metadata', {})
            fit = record.get('geometry') or {}
            axes = fit.get('axes')
            ratio = f'{min(axes)/max(axes):.6f}' if axes and min(axes) > 0 else '未知'
            stream.write(f"{record.get('order_index', 0) + 1}. {record['file']} "
                         f"[{capture.get('capture_time') or '拍摄时间未知'}] {record['status']}; "
                         f"曝光={capture.get('exposure_seconds')}s, ISO={capture.get('iso')}; "
                         f"r={fit.get('radius')}px, 轴比={ratio}, RMS={fit.get('rms')}px\n")
        stream.write('\n逐帧元数据提醒（不代表几何定位失败）：\n')
        for record in report['frames']:
            warnings = list(record.get('capture_metadata', {}).get('warnings', []))
            warnings.extend(record.get('metadata_write', {}).get('warnings', []))
            if warnings:
                stream.write(f"{record['file']}: {'; '.join(warnings)}\n")
    os.replace(path + '.tmp', path)


def _reference(input_folder, filenames, specified, params, strong_denoise, log_box):
    if specified:
        if not os.path.isfile(specified):
            raise ValueError(f'参考图不存在：{specified}')
        image, result = _load_and_analyze(specified, params, strong_denoise)
        if result.geometry is None or result.geometry.reasons:
            detail = '; '.join(result.geometry.reasons) if result.geometry else result.reason
            raise ValueError(f'参考图月缘不可靠，请换一张月缘完整的参考图：{detail}')
        return specified, image, result
    # Sample across the list, not just its often equally obscured first files.
    indices = np.unique(np.linspace(0, len(filenames) - 1, min(12, len(filenames))).astype(int))
    best = None
    for count, i in enumerate(indices, 1):
        path = safe_join(input_folder, filenames[i])
        log(f'参考图检查 {count}/{len(indices)}: {filenames[i]}', log_box)
        try:
            image, result = _load_and_analyze(path, params, strong_denoise)
        except Exception as exc:
            log(f'  跳过参考候选：{exc}', log_box)
            continue
        fit = result.geometry
        if fit is not None and not fit.reasons:
            score = (fit.coverage, -fit.spread, -fit.rms)
            if best is None or score > best[0]:
                best = score, path, image, result
    if best is None:
        raise ValueError('未找到可靠参考图。请选择月缘较完整的参考图并确认半径范围。')
    return best[1:]


def _refine_translation(reference_gray, image, center, radius, shift, diagnostics=None, *,
                        limb_pair=None, reference_rotation_deg=None, color_pair=None):
    """Optional reference-texture refinement; render original pixels only once."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    matrix = np.float32([[1, 0, shift[0]], [0, 1, shift[1]]])
    moved_gray = cv2.warpAffine(gray, matrix, (gray.shape[1], gray.shape[0]), flags=cv2.INTER_LINEAR)
    result = refine_alignment_multi_roi(
        reference_gray, moved_gray, *center, radius,
        n_rois=24, roi_size=max(64, min(128, int(radius * .18))), search=12,
        use_phasecorr=True, use_ecc=False, base_shift=(0., 0.), max_refine_delta_px=6.,
        diagnostics=diagnostics, limb_pair=limb_pair, original_target_gray=gray,
        reference_rotation_deg=reference_rotation_deg, color_pair=color_pair,
    )
    matrix2 = result[0] if isinstance(result, tuple) and result else None
    if (matrix2 is not None and result[1] > 0 and result[2] >= 6
            and np.all(np.isfinite(matrix2)) and np.allclose(matrix2[:, :2], np.eye(2), atol=1e-6)):
        delta = matrix2[:, 2]
        if np.linalg.norm(delta) <= 6:
            return shift + delta
    return shift


def _rotation_fallbacks(report):
    return [row for row in report['frames'] if row['status'] == 'saved'
            and 'field_rotation' in row and not row['field_rotation']['accepted']]


def _output_matrix(shift, reference_center, angle_deg=0.):
    """Translate first, then rotate about the fixed reference center, in one warp."""
    if not angle_deg:
        # Preserve the existing translation-only rasterization exactly.
        return np.float32([[1, 0, shift[0]], [0, 1, shift[1]]])
    matrix = cv2.getRotationMatrix2D((0., 0.), angle_deg, 1.)
    center = np.asarray(reference_center, dtype=float)
    matrix[:, 2] = center - matrix[:, :2] @ (center - shift)
    return matrix


def align_moon_images_incremental(input_folder, output_folder, hough_params,
                                 log_box=None, debug_mode=False, debug_image_basename='',
                                 completion_callback=None, progress_callback=None,
                                 reference_image_path=None, use_advanced_alignment=False,
                                 alignment_method='auto', strong_denoise=False, workers=None,
                                 correct_field_rotation=False):
    """Translate and, only on request, align the lunar orientation to the reference.

    alignment_method is a deprecated compatibility argument. All legacy names
    explicitly select the SAME unified experimental texture estimator.
    """
    report = None
    try:
        input_folder, output_folder = normalize_path(input_folder), normalize_path(output_folder)
        if os.path.normcase(os.path.realpath(input_folder)) == os.path.normcase(os.path.realpath(output_folder)):
            raise ValueError('输入和输出目录不能相同。')
        validate_radius_bounds(hough_params[:2])
        if not ensure_dir_exists(output_folder):
            raise ValueError(f'无法创建输出文件夹：{output_folder}')
        filenames = sorted(name for name in os.listdir(input_folder)
                           if not name.startswith('._') and os.path.splitext(name)[1].lower() in SUPPORTED_EXTS
                           and os.path.isfile(safe_join(input_folder, name)))
        if not filenames:
            raise ValueError('输入目录没有支持的图片。')
        collisions = [name for name in filenames if os.path.exists(safe_join(output_folder, f'aligned_{name}'))]
        if collisions:
            raise ValueError('输出目录已有同名对齐图，请选择新的输出目录，避免混合不同算法结果。')
        log(f'月食圆面对齐工具 V{VERSION} — 逐帧独立、半径范围内浮动', log_box)
        log('阶段 1/3：读取原始拍摄时间与曝光（只读文件头）', log_box)
        reference_candidates = filenames
        filenames, capture_metadata, capture_order, exposure_groups = _capture_inventory(
            input_folder, filenames, log_box, progress_callback)
        log(f"排序依据={capture_order['mode']}；HDR 曝光候选组={len(exposure_groups)}；"
            f"元数据检查={capture_order['scan_seconds']:.3f}s", log_box)
        for warning in capture_order.get('warnings', []):
            log(f'  [拍摄时间] {warning}', log_box)
        log('阶段 2/3：选择并验证参考图（不约束目标月面形状）', log_box)
        # Preserve the existing reference candidate set and selection: sorting
        # is organizational, not a way to change the alignment anchor.
        ref_path, reference_image, ref_analysis = _reference(
            input_folder, reference_candidates, reference_image_path, hough_params, strong_denoise, log_box)
        reference = ref_analysis.geometry
        canonical_ref = os.path.normcase(os.path.realpath(ref_path))
        reference_filename = next((name for name in filenames
            if os.path.normcase(os.path.realpath(safe_join(input_folder, name))) == canonical_ref), None)
        # Header-only inspection protects mixed-resolution collections from a
        # small reference causing an overly optimistic worker memory budget.
        largest_bytes = reference_image.nbytes
        for name in filenames:
            header = capture_metadata[name]
            if header.get('width') and header.get('height'):
                largest_bytes = max(largest_bytes, header['width'] * header['height'] * 8)
        worker_count = choose_analysis_workers(largest_bytes, workers)
        log(f'阶段 3/3：{len(filenames)} 张；分析并行={worker_count}，后台写入=1；有界队列', log_box)
        log('可疑或失败帧将跳过，并写入 alignment-review.txt；不会使用上一帧补位置。', log_box)
        if use_advanced_alignment:
            log('实验性 AP 使用双向光流和月缘复测核对月心位移。分析副本可临时补偿场旋，输出方向由场旋开关决定。', log_box)
            if alignment_method != 'auto':
                log(f'旧实验选项 {alignment_method!r} 已合并，使用统一纹理微调。', log_box)
        ref_gray = rotation_reference = None
        measure_rotation = use_advanced_alignment or correct_field_rotation
        if measure_rotation:
            ref_gray = (cv2.cvtColor(reference_image, cv2.COLOR_BGR2GRAY)
                        if reference_image.ndim == 3 else reference_image)
            try:
                rotation_reference = prepare_rotation(ref_gray, reference)
                rotation_error = rotation_reference.reason
            except Exception as exc:
                rotation_error = f'{type(exc).__name__}: {exc}'
            if rotation_error:
                log(f'参考图方向无法确认，跳过场旋补偿：{rotation_error}', log_box)
        if correct_field_rotation:
            log('校正场旋：整张照片随月面旋转，保持原画幅，空白处填黑。无法确认角度时只做平移。', log_box)
        else:
            log('保留原始方向，仅平移输出。', log_box)
        report = {'version': VERSION, 'detector': 'independent-continuous-shape-v2', 'reference': os.path.realpath(ref_path),
                  'reference_geometry': asdict(reference), 'parameters': list(hough_params),
                  'shape_regularization': SHAPE_REGULARIZATION,
                  'workers': worker_count, 'strong_denoise': strong_denoise,
                  'experimental_texture': use_advanced_alignment,
                  'texture_algorithm': TEXTURE_ALGORITHM if use_advanced_alignment else None,
                  'correct_field_rotation': correct_field_rotation,
                  'capture_order': capture_order, 'exposure_groups': exposure_groups,
                  'reference_capture_metadata': (capture_metadata[reference_filename]
                      if reference_filename is not None else read_capture_metadata(ref_path)),
                  'frames': []}
        order_index = {name: index for index, name in enumerate(filenames)}
        exposure_group = {name: group['id'] for group in exposure_groups for name in group['files']}

        def frame_metadata(filename):
            return {'order_index': order_index[filename], 'capture_metadata': capture_metadata[filename],
                    'exposure_group': exposure_group.get(filename)}

        paths = [safe_join(input_folder, name) for name in filenames
                 if os.path.normcase(os.path.realpath(safe_join(input_folder, name))) != canonical_ref]
        pending = deque()

        def finish_write():
            future, record = pending.popleft()
            try:
                ok, metadata_write = future.result()
                record['metadata_write'] = metadata_write
                if not ok:
                    raise OSError('图像保存失败')
                record['status'] = 'saved'
                log(f"  ✓ {record['file']}: shift=({record['shift'][0]:.2f}, {record['shift'][1]:.2f})", log_box)
                for warning in metadata_write.get('warnings', []):
                    log(f"  [元数据] {record['file']}: {warning}", log_box)
            except Exception as exc:
                record.update(status='failed', reason=f'写入失败：{exc}')
                log(f"  ✗ {record['file']}: {record['reason']}", log_box)

        start_all = time.perf_counter()
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix='lunar-writer') as writer:
            if reference_filename is not None:
                record = {'file': reference_filename, 'status': 'pending', 'shift': [0., 0.],
                          'geometry': asdict(reference), 'method': 'reference', 'timings': ref_analysis.timings,
                          **frame_metadata(reference_filename)}
                report['frames'].append(record)
                pending.append((writer.submit(_write_frame, ref_path,
                                               safe_join(output_folder, f'aligned_{reference_filename}'), reference_image), record))
            for index, (path, loaded, error) in enumerate(iter_frame_analyses(paths, hough_params, worker_count, strong_denoise), 1):
                filename = os.path.basename(path)
                record = {'file': filename, 'status': 'skipped', 'reason': '', **frame_metadata(filename)}
                report['frames'].append(record)
                if progress_callback:
                    progress_callback(10 + int(85 * index / max(1, len(paths))), f'分析 {index}/{len(paths)}: {filename}')
                if error is not None:
                    record.update(status='failed', reason=f'{type(error).__name__}: {error}')
                    log(f'  ✗ {filename}: {record["reason"]}', log_box)
                    continue
                image, analysis = loaded
                fit = analysis.geometry
                record.update(method=analysis.method, timings=analysis.timings,
                              geometry=asdict(fit) if fit else None)
                if fit is not None:
                    log(f'  [月缘] {filename}: {fit.model}, r={fit.radius:.2f}px, '
                        f'coverage={fit.coverage:.0%}, RMS={fit.rms:.2f}px, '
                        f'轴比={min(fit.axes)/max(fit.axes):.5f}, 形状敏感性={fit.shape_sensitivity:.2f}px, '
                        f'分弧偏移={fit.spread:.2f}px, '
                        f'分析={sum(v for k, v in analysis.timings.items() if k != "read"):.3f}s', log_box)
                if fit is None or fit.reasons:
                    record['reason'] = '; '.join(fit.reasons) if fit else analysis.reason
                    log(f'  ⚠ 需复查，跳过 {filename}: {record["reason"]}', log_box)
                    del image, loaded
                    continue
                shift = np.asarray(reference.center) - fit.center
                angle = 0.
                if measure_rotation:
                    start_rotation = time.perf_counter()
                    gray = image
                    try:
                        if image.ndim == 3:
                            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                        if rotation_error:
                            rotation = dict(accepted=False, angle_deg=0., reason=f'参考图：{rotation_error}')
                        else:
                            rotation = estimate_rotation(rotation_reference, prepare_rotation(gray, fit))
                    except Exception as exc:
                        rotation = dict(accepted=False, angle_deg=0., reason=f'{type(exc).__name__}: {exc}')
                    record['timings']['field_rotation'] = time.perf_counter() - start_rotation
                    if rotation['accepted']:
                        angle = rotation['angle_deg']
                    if correct_field_rotation:
                        record['field_rotation'] = rotation
                        if rotation['accepted']:
                            log(f'  [场旋] {filename}: 校正 {angle:+.3f}°（正值逆时针）', log_box)
                        else:
                            log(f"  [场旋] {filename}: 保留原方向 — {rotation['reason']}", log_box)
                if use_advanced_alignment:
                    record['limb_shift'] = shift.tolist()
                    texture = {}
                    start_texture = time.perf_counter()
                    try:
                        # The measured correction turns the target to the reference.
                        # AP turns the reference the other way, so its correction
                        # can be added to shift directly in the original image axes.
                        shift = _refine_translation(ref_gray, gray, reference.center, reference.radius, shift,
                                                    diagnostics=texture, limb_pair=(reference, fit),
                                                    color_pair=(reference_image, image)
                                                    if reference_image.ndim == image.ndim == 3 else None,
                                                    reference_rotation_deg=-angle if rotation['accepted'] else None)
                    except Exception as exc:
                        texture.update(accepted=False, reason=f'{type(exc).__name__}: {exc}', correction=[0., 0.])
                    texture['rotation_estimate_deg'] = angle if rotation['accepted'] else None
                    if not rotation['accepted']:
                        texture['rotation_reason'] = rotation['reason']
                    record['texture_refinement'] = texture
                    record['timings']['texture'] = time.perf_counter() - start_texture
                    label = 'AP 光流' if texture.get('method') == 'flow' else 'AP'
                    if texture.get('reference_rotation_deg'):
                        label += f" 分析副本旋转 {texture['reference_rotation_deg']:+.3f}°"
                    if texture.get('limb_recheck', {}).get('accepted'):
                        label += ' 月缘复测'
                    if texture.get('axis_recheck', {}).get('accepted'):
                        label += ' 单轴复核'
                    if texture.get('accepted'):
                        dx, dy = texture['correction']
                        log(f'  [{label}] {filename}: 采用 ({dx:.3f}, {dy:.3f})px，'
                            f'有效点 {texture["inliers"]}/{texture["matched"]}', log_box)
                    else:
                        log(f'  [{label}] {filename}: 保留月缘结果 — {texture.get("reason", "未通过校验")}', log_box)
                if measure_rotation:
                    del gray
                start_warp = time.perf_counter()
                matrix = _output_matrix(shift, reference.center, angle if correct_field_rotation else 0.)
                if correct_field_rotation:
                    record['matrix'] = matrix.tolist()
                aligned = cv2.warpAffine(image, matrix, (image.shape[1], image.shape[0]),
                                         flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                record['timings']['warp'] = time.perf_counter() - start_warp
                record.update(shift=shift.tolist(), status='pending')
                if debug_mode and filename == debug_image_basename:
                    debug = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
                    cv2.ellipse(debug, (fit.center, (2 * fit.axes[0], 2 * fit.axes[1]), math.degrees(fit.angle)), (0, 255, 0), 2)
                    imwrite_unicode(safe_join(output_folder, 'debug', filename), debug)
                pending.append((writer.submit(_write_frame, path, safe_join(output_folder, f'aligned_{filename}'), aligned), record))
                if len(pending) >= 2:
                    finish_write()
                del image, loaded, aligned
            while pending:
                finish_write()
        report['seconds'] = time.perf_counter() - start_all
        metadata_warnings = sum(bool(record.get('metadata_write', {}).get('warnings')) for record in report['frames'])
        report['metadata_write_warning_frames'] = metadata_warnings
        saved = sum(record['status'] == 'saved' for record in report['frames'])
        review = len(report['frames']) - saved
        message = f'处理完成：保存 {saved}/{len(filenames)} 张，跳过/失败 {review} 张。'
        if use_advanced_alignment:
            checks = [r['texture_refinement'] for r in report['frames']
                      if r['status'] == 'saved' and 'texture_refinement' in r]
            applied = sum(bool(check.get('accepted')) for check in checks)
            rechecks = [c['limb_recheck'] for c in checks if 'limb_recheck' in c]
            from_rim = sum(c['accepted'] for c in rechecks)
            report['limb_recheck_summary'] = dict(evaluated=len(rechecks), applied=from_rim)
            trials = [c['axis_recheck'] for c in checks if 'axis_recheck' in c]
            from_axis = sum(c['accepted'] for c in trials)
            report['axis_recheck_summary'] = dict(evaluated=len(trials), applied=from_axis)
            flow_count = sum(c.get('method') == 'flow' and bool(c.get('accepted'))
                             and 'limb_recheck' not in c for c in checks)
            compensated = sum(bool(check.get('reference_rotation_deg')) for check in checks)
            report['ap_rotation_compensated_frames'] = compensated
            message += (f'\nAP 微调 {applied} 张（其中光流 {flow_count} 张，月缘复测 {from_rim} 张，单轴复核 {from_axis} 张），'
                        f'保留月缘位移 {len(checks) - applied} 张（不含参考图）。'
                        f'\nAP 分析时临时补偿场旋 {compensated} 张。')
        _write_reports(output_folder, report)
        unrotated = len(_rotation_fallbacks(report))
        if correct_field_rotation:
            confirmed = sum(row['status'] == 'saved' and row.get('field_rotation', {}).get('accepted', False)
                            for row in report['frames'])
            message += f'\n场旋校正 {confirmed} 张，角度未确认、仅平移保存 {unrotated} 张（不含参考图）。'
        if review or unrotated:
            message += '\n请查看 alignment-review.txt 和 alignment-report.json。'
        if metadata_warnings:
            message += f'\n{metadata_warnings} 张输出的元数据保存有提醒，详情见 capture-summary.txt。'
        message += '\n拍摄时间及曝光候选组见 capture-summary.txt。'
        log(message, log_box)
        if progress_callback:
            progress_callback(100, '已完成，需复查' if review or unrotated else '处理完成')
        if completion_callback:
            completion_callback(True, message)
        return report
    except Exception as exc:
        if report is not None:
            report['fatal_error'] = f'{type(exc).__name__}: {exc}'
            try:
                _write_reports(output_folder, report)
            except OSError:
                pass
        log(f'处理失败：{exc}', log_box)
        if completion_callback:
            completion_callback(False, str(exc))
        return None
