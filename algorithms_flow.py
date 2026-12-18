"""Pair-local optical flow for sparse AP matches with incomplete coverage.

Estimate the target motion relative to the two independently measured limb
centers. The spatial derivative describes nuisance motion only. No pixels are
rendered, no frame history is kept, and the caller owns the correction limits.
"""
import math

import cv2
import numpy as np


_MIN_POINTS = 20
_WINDOW = 51
_MAX_PATCH_ERROR = 18.  # mean absolute error in locally normalized 8-bit samples


def max_tangential_drift(radius):
    """Largest edge displacement handled by the small-rotation model, in px."""
    return min(.02 * radius, 6.)


def _normalize(gray):
    """Local gain/offset removal on an analysis copy, retaining lost-data flags."""
    raw = gray.astype(np.float32)
    if not np.isfinite(raw).all():
        return None
    valid = np.ones(gray.shape, bool)
    if np.issubdtype(gray.dtype, np.integer):
        valid = (gray > 0) & (gray < np.iinfo(gray.dtype).max)
    if gray.dtype != np.uint8:
        # A 16-bit TIFF can hold e.g. unscaled 12-bit data. Estimate the
        # working range on this crop, without clipping the original samples.
        low, high = np.percentile(raw, (1., 99.5))
        if high <= low or (np.issubdtype(gray.dtype, np.integer) and high - low < 8):
            return None
        raw = (raw - float(low)) * (255. / float(high - low))
    z = cv2.GaussianBlur(raw, (0, 0), 1.8)
    mean = cv2.GaussianBlur(z, (0, 0), 16.)
    sigma = np.sqrt(np.maximum(0., cv2.GaussianBlur(z*z, (0, 0), 16.) - mean*mean))
    coverage = cv2.boxFilter(valid.astype(np.float32), -1, (_WINDOW+2, _WINDOW+2))
    # LK requires 8-bit input. Retain the original depth through all filters,
    # and never multiply the matching image by the support mask.
    local = np.clip(128. + 44. * (z - mean) / np.maximum(2., sigma), 1., 254.)
    return local.astype(np.uint8), (coverage > .95) & (sigma > 1.4)


def _supported(valid, points):
    """Only use complete patches on the image, including at the fitted endpoint."""
    height, width = valid.shape
    margin = _WINDOW // 2 + 2
    inside = np.all((points >= margin) & (points < [width-margin, height-margin]), axis=1)
    x, y = np.rint(points[inside]).astype(int).T
    inside[inside] = valid[y, x]
    return inside


def _track(a, b, origins, seeds, target_valid):
    """Start each direction at the independent limb prediction, never at zero."""
    options = dict(winSize=(_WINDOW, _WINDOW), maxLevel=2,
                   criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 45, .001),
                   flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
    fwd, status, error = cv2.calcOpticalFlowPyrLK(a, b, origins, seeds.copy(), **options)
    good = (status.ravel() != 0) & (error.ravel() < _MAX_PATCH_ERROR) & _supported(target_valid, fwd)
    indices = np.flatnonzero(good)
    if len(indices) < _MIN_POINTS:
        return None
    rev, status, error = cv2.calcOpticalFlowPyrLK(b, a, fwd[indices],
                                                 origins[indices], **options)
    good = ((status.ravel() != 0) & (error.ravel() < _MAX_PATCH_ERROR) &
            (np.linalg.norm(rev - origins[indices], axis=1) < .25))
    indices = indices[good]
    return indices, fwd[indices] - seeds[indices]


def robust_motion_fit(design, motion):
    """Cauchy IRLS for a small, full-rank spatial motion model."""
    weight = np.ones((len(design), 1))
    for _ in range(8):
        fit, _, rank, _ = np.linalg.lstsq(weight * design, weight * motion, rcond=None)
        if rank < design.shape[1] or not np.isfinite(fit).all():
            return None
        error = np.linalg.norm(motion - design @ fit, axis=1)
        weight = (1. / np.sqrt(1. + (error / .35)**2))[:, None]
    return fit


def _center_motion(points, motion, radius, info):
    """Estimate the intercept only where surrounded by stable correspondences."""
    design = np.column_stack((np.ones(len(points)), points))
    fit = robust_motion_fit(design, motion)
    if fit is None:
        info['reason'] = '光流点位分布退化'
        return None
    keep = np.linalg.norm(motion - design @ fit, axis=1) <= .70
    info['inliers'] = int(keep.sum())
    if keep.sum() < _MIN_POINTS or keep.mean() < .75:
        info['reason'] = '光流位移缺少一致性'
        return None
    points, design, motion = points[keep], design[keep], motion[keep]
    hull = cv2.convexHull(points.astype(np.float32))
    margin = cv2.pointPolygonTest(hull, (0., 0.), True)
    info['hull_margin_r'] = float(margin)
    quadrants = (points[:, 0] >= 0).astype(int) + 2 * (points[:, 1] >= 0).astype(int)
    if margin < .05 or len(np.unique(quadrants)) < 3 or np.min(np.ptp(points, axis=0)) < .6:
        info['reason'] = '光流点未充分围住月心'
        return None
    fit = robust_motion_fit(design, motion)
    if fit is None:
        info['reason'] = '光流中心拟合不稳定'
        return None
    # One row per image coordinate, in pixels of drift per reference radius.
    gradient = fit[1:].T
    drift = float((gradient[1, 0] - gradient[0, 1]) * .5)
    info['gradient_px'] = gradient.tolist()
    info['tangential_drift_at_radius_px'] = drift
    if abs(drift) > max_tangential_drift(radius):
        info['reason'] = '光流场旋过大'
        return None
    sectors = np.floor(np.mod(np.arctan2(points[:, 1], points[:, 0]), 2*np.pi) * 3/np.pi)
    changes = []
    for sector in np.unique(sectors):
        use = sectors != sector
        subset = robust_motion_fit(design[use], motion[use])
        if subset is None:
            info['reason'] = '去掉扇区后光流中心拟合不稳定'
            return None
        changes.append(float(np.linalg.norm(subset[0] - fit[0])))
    info['leave_out_px'] = max(changes)
    if max(changes) > .15:
        info['reason'] = '去掉扇区后光流中心修正不稳定'
        return None
    return fit[0]


def sample_flow(ref_gray, target_gray, ref_geometry, target_geometry, diagnostics, *, extended=False):
    """Measure pair-local displacements at normalized reference positions.

    Use the original target raster and the same oriented reference as AP.
    Only corresponding interior patches enter the fit. Local crops can have
    different origins because target and reference positions are unrelated.
    """
    info = diagnostics
    info.clear()
    info.update(candidates=0, matched=0, inliers=0, reason='')
    radius = ref_geometry.radius
    if (ref_gray.ndim != 2 or ref_gray.shape != target_gray.shape or
            ref_geometry.reasons or target_geometry.reasons or
            not np.isfinite(radius) or radius < 128):
        info['reason'] = '月盘尺寸或几何不适合光流'
        return None
    # Keep the original lattice for the independent affine checks. The sphere
    # needs more radial leverage but a 51x51 patch must still clear the rim.
    if extended:
        edge = min(*ref_geometry.axes, *target_geometry.axes)
        margin = math.sqrt(2.) * (_WINDOW // 2) + 9.
        reach = min(.90, (edge - margin) / radius)
        if reach < .80:
            info['reason'] = '月盘过小，外圈窗口会接触月缘'
            return None
        step, n = .065, 17
    else:
        step, n, reach = .10, 10, .79
    y, x = np.mgrid[-n:n+1, -n:n+1]
    grid = np.stack((step*(x+.5*(y % 2)) + .03, .875*step*y - .0425), axis=-1)
    offsets = grid[np.linalg.norm(grid, axis=-1) < reach] * radius
    extent = int(math.ceil(radius)) + 64
    size = np.minimum(ref_gray.shape[::-1], 2*extent)
    farthest = np.asarray(ref_gray.shape[::-1]) - size
    patches = []
    for gray, geom in ((ref_gray, ref_geometry), (target_gray, target_geometry)):
        center = np.asarray(geom.center, dtype=float)
        if not np.isfinite(center).all() or np.any(center < 0) or np.any(center >= gray.shape[::-1]):
            info['reason'] = '月心超出光流分析范围'
            return None
        start = np.clip(np.rint(center).astype(int) - extent, 0, farthest)
        sx, sy = start
        patch = _normalize(gray[sy:sy+size[1], sx:sx+size[0]])
        if patch is None:
            info['reason'] = '光流分析缺少有效灰度变化'
            return None
        patches.append((*patch, (offsets + center - start).astype(np.float32)))
    (a, va, origins), (b, vb, seeds) = patches
    valid = _supported(va, origins) & _supported(vb, seeds)
    info['candidates'] = int(valid.sum())
    if valid.sum() < _MIN_POINTS:
        info['reason'] = '光流的共同可用区域不足'
        return None
    tracked = _track(a, b, origins[valid], seeds[valid], vb)
    if tracked is not None:
        indices, motion = tracked
        points = offsets[valid][indices]
        if extended:
            # Also check the actual endpoint, including motion away from the seed.
            safe = np.linalg.norm(points + motion, axis=1) < min(target_geometry.axes) - margin + 4.
            points, motion = points[safe], motion[safe]
        info['matched'] = len(points)
        if len(points) >= _MIN_POINTS:
            return points / radius, motion
    info['reason'] = '通过双向检查的光流点不足'
    return None


def estimate_flow(ref_gray, target_gray, ref_geometry, target_geometry, diagnostics):
    """Return residual motion at the center after all affine support checks."""
    samples = sample_flow(ref_gray, target_gray, ref_geometry, target_geometry, diagnostics)
    if samples is None:
        return None
    return _center_motion(*samples, ref_geometry.radius, diagnostics)


def check_field(gradient, shapes, radius, predicted, vectors, min_inliers, info):
    """Enforce the same independent limb and AP checks on both flow models."""
    linear = np.eye(2) + gradient / radius
    unit_map = np.linalg.solve(shapes[1], linear @ shapes[0])
    error = float(np.max(np.abs(np.linalg.svd(unit_map, compute_uv=False) - 1.)) * radius)
    info['shape_error_px'] = error
    if error > .85:
        return '光流形变与独立测得的月缘不符'
    residual = vectors - predicted
    agree = np.linalg.norm(residual, axis=1) <= .65
    info['ap_agree'] = int(agree.sum())
    info['ap_bias_px'] = float(np.linalg.norm(np.median(residual, axis=0)))
    if agree.sum() < min_inliers or agree.mean() < .75 or info['ap_bias_px'] > .22:
        return '光流与原 AP 纹理位移不一致'
    return ''
