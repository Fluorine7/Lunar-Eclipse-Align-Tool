"""Offline experiment to separate a small viewing change from disk translation.

After undoing the *reference* ellipse, a point on the visible unit sphere
has depth z = sqrt(1 - u² - v²). A small 3D rotation produces a displacement
proportional to z in addition to in-plane rotation. Thus, in target pixels,

    motion = translation + gradient @ (position / radius) + surface * z

The gradient accounts for projected size, shear and residual roll. This
offline analysis estimates apparent motion only. It never renders an image
or feeds a correction to the AP pipeline.
"""
import numpy as np
import cv2

from algorithms_flow import check_field, max_tangential_drift, robust_motion_fit, sample_flow


def _depth(points, ref_shape, radius):
    unit = np.linalg.solve(ref_shape, points.T * radius).T
    return np.sqrt(np.maximum(0., 1. - np.sum(unit**2, axis=1)))


def _trimmed_fit(design, motion):
    """Determine inliers using only the points available for this fit."""
    fit = robust_motion_fit(design, motion)
    if fit is None:
        return None, None
    keep = np.linalg.norm(motion - design @ fit, axis=1) <= .70
    if keep.sum() < 20:
        return None, keep
    return robust_motion_fit(design[keep], motion[keep]), keep


def _validate_sectors(design, motion, sectors, fit, anchored, info):
    """Compare three predictions without using test points for outlier selection."""
    errors = np.zeros(3)
    shifts, surfaces = [], []
    for sector in np.unique(sectors):
        test = sectors == sector
        for j, matrix in enumerate((design[:, :3], design[:, 1:], design)):
            model, _ = _trimmed_fit(matrix[~test], motion[~test])
            if model is None:
                return None, '移除扇区后无法区分球面变化与平移'
            # Score even outliers on unseen points, bounding their influence.
            error = np.linalg.norm(motion[test] - matrix[test] @ model, axis=1)
            errors[j] += np.minimum(error, 1.).sum()
            if j == 1:
                surfaces.append(float(np.linalg.norm(model[-1] - anchored[-1])))
            elif j == 2:
                shifts.append(float(np.linalg.norm(model[0] - fit[0])))
    affine, fixed, free = errors / len(motion)
    info.update(leave_out_px=max(shifts), anchored_leave_out_px=max(surfaces),
                affine_cv_px=float(affine), anchored_cv_px=float(fixed), sphere_cv_px=float(free))
    # The free fit has two extra parameters. Require a real predictive
    # advantage over both alternatives before allowing a center correction.
    gain = max(.015, .05 * affine)
    if max(shifts) <= .15 and affine - free >= gain and fixed - free >= max(.005, .02 * fixed):
        return fit, ''
    if max(surfaces) <= .15 and affine - fixed >= gain:
        info['model'] = 'anchored'
        return np.vstack((np.zeros(2), anchored)), ''
    if max(shifts) > .15:
        return None, '去掉扇区后球面模型的月心修正不稳定'
    return None, '球面模型未明显改善留出扇区的预测'


def fit_sphere(points, motion, ref_shape, radius, info):
    """Fit measured motion on a broad disk, rejecting ambiguous depth terms."""
    depth = _depth(points, ref_shape, radius)
    design = np.column_stack((np.ones(len(points)), points, depth))
    fit, keep = _trimmed_fit(design, motion)
    if fit is None:
        return None, '球面深度与平移无法区分'
    info['inliers'] = int(keep.sum())
    if keep.sum() < 40 or keep.mean() < .75:
        return None, '球面拟合的可靠光流点不足'
    xy = points[keep]
    hull = cv2.convexHull(xy.astype(np.float32))
    sectors = np.floor(np.mod(np.arctan2(points[:, 1], points[:, 0]), 2*np.pi) * 3/np.pi)
    if (cv2.pointPolygonTest(hull, (0., 0.), True) < .05 or
            np.min(np.ptp(xy, axis=0)) < .6 or len(np.unique(sectors[keep])) < 5):
        return None, '球面采样没有充分围住月心'
    # If all points lie on a narrow arc, depth can be almost exactly
    # reproduced by a constant plus a gradient. Never extrapolate from it.
    base, z = design[keep, :3], depth[keep]
    residual = z - base @ np.linalg.lstsq(base, z, rcond=None)[0]
    info['depth_rms'] = float(np.sqrt(np.mean(residual**2)))
    if info['depth_rms'] < .09 or np.sum(z > .92) < 6 or np.sum(z < .70) < 6:
        return None, '月面内外圈的深度跨度不足'
    anchored, fixed_keep = _trimmed_fit(design[:, 1:], motion)
    if anchored is None:
        return None, '无法验证固定月心模型'
    info.update(model='free', translation_px=(-fit[0]).tolist(), surface_px=fit[3].tolist(),
                free_translation_px=(-fit[0]).tolist(), anchored_surface_px=anchored[-1].tolist())
    fit, reason = _validate_sectors(design, motion, sectors, fit, anchored, info)
    if reason:
        return None, reason
    if info['model'] == 'anchored':
        if fixed_keep.sum() < 40 or fixed_keep.mean() < .75:
            return None, '固定月心的球面拟合缺少一致性'
        info.update(translation_px=[0., 0.], surface_px=fit[3].tolist())
    info['gradient_px'] = fit[1:3].T.tolist()
    if np.linalg.norm(fit[3]) > .02 * radius:
        return None, '球面视角变化超出小角度模型范围'
    if abs((fit[1, 1] - fit[2, 0]) * .5) > max_tangential_drift(radius):
        return None, '球面模型的剩余场旋过大'
    return fit, ''


def sphere_motion(ref_gray, original_gray, limb_pair, shapes, centers, vectors, min_inliers, info):
    """Compare a trial spherical fit with independently measured AP vectors."""
    ref, target = limb_pair
    samples = sample_flow(ref_gray, original_gray, ref, target, info, extended=True)
    if samples is None:
        return None, info['reason']
    fit, reason = fit_sphere(*samples, shapes[0], ref.radius, info)
    if fit is None:
        return None, reason
    points = (np.asarray(centers) - ref.center) / ref.radius
    z = _depth(points, shapes[0], ref.radius)
    predicted = fit[0] + points @ fit[1:3] + z[:, None] * fit[3]
    reason = check_field(fit[1:3].T, shapes, ref.radius, predicted, vectors, min_inliers, info)
    return (None, reason) if reason else (fit[0], '')
