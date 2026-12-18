"""Alignment points (APs) measured AFTER independent limb alignment.

Measured displacement is target relative to reference; the returned matrix is
its INVERSE, applied to the target. No previous frame, clock deadline or
cross-pair cache participates. Only the estimated disk translation can be
applied. Spatial trends in the APs are nuisance terms, never image warps.
"""
import math
from typing import NamedTuple

import cv2
import numpy as np

from algorithms_flow import check_field, estimate_flow, max_tangential_drift
from algorithms_axis import recheck_axis
from algorithms_rim import recheck_limb

TEXTURE_ALGORITHM = 'limb-guarded-ap-flow-v8'


class _Features(NamedTuple):
    fine: np.ndarray
    coarse: np.ndarray
    noise: np.ndarray
    valid: np.ndarray
    detail: np.ndarray


def _prepare(gray):
    if gray.ndim != 2 or not np.isfinite(gray).all():
        raise ValueError('纹理微调需要有限值的二维灰度图')
    raw = gray.astype(np.float32)
    low, high = np.percentile(raw, (1, 99.5))
    if high <= low:
        return None
    valid = np.ones(gray.shape, bool)
    if np.issubdtype(gray.dtype, np.integer):
        valid &= (gray > 0) & (gray < np.iinfo(gray.dtype).max)
        # Don't let a high-pass halo beside lost data become the AP itself.
        valid = cv2.erode(valid.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    raw = (raw - float(low)) / float(high - low)  # No clipping or per-tile CLAHE.
    fine = cv2.GaussianBlur(raw, (0, 0), 1.2) - cv2.GaussianBlur(raw, (0, 0), 6.)
    coarse = cv2.GaussianBlur(raw, (0, 0), 2.4) - cv2.GaussianBlur(raw, (0, 0), 9.)
    noise = raw - cv2.GaussianBlur(raw, (0, 0), .7)
    detail = cv2.GaussianBlur(raw, (0, 0), .85) - cv2.GaussianBlur(raw, (0, 0), 2.)
    return _Features(fine, coarse, noise, valid, detail)


def _zncc(a, b):
    a = a.astype(np.float64) - float(np.mean(a))
    b = b.astype(np.float64) - float(np.mean(b))
    norm = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.sum(a * b) / norm) if norm > 1e-12 else -1.


def _patch(image, x, y, width, height):
    if x < 0 or y < 0 or x + width > image.shape[1] or y + height > image.shape[0]:
        return None
    return cv2.getRectSubPix(image, (width, height), (x + (width - 1) / 2, y + (height - 1) / 2))


def _match_roi_zncc_local(ref_patch, tgt_img, x, y, search=12, mask_patch=None):
    """True zero-mean normalized correlation; return displacement, NOT warp.

    Only complete interior patches are used. A nontrivial mask is refused so a
    common artificial mask edge cannot become the matched feature.
    """
    h, w = ref_patch.shape
    if mask_patch is not None and not np.all(mask_patch):
        return 0., 0., -1.
    x0, y0 = max(0, int(x) - search), max(0, int(y) - search)
    x1 = min(tgt_img.shape[1], int(x) + w + search)
    y1 = min(tgt_img.shape[0], int(y) + h + search)
    crop = tgt_img[y0:y1, x0:x1]
    if crop.shape[0] < h or crop.shape[1] < w or ref_patch.std() < 1e-7:
        return 0., 0., -1.
    res = cv2.matchTemplate(crop, ref_patch, cv2.TM_CCOEFF_NORMED)
    res = np.nan_to_num(res, nan=-1., posinf=-1., neginf=-1.)
    _, peak, _, (px, py) = cv2.minMaxLoc(res)
    if px == 0 or py == 0 or px == res.shape[1] - 1 or py == res.shape[0] - 1:
        return 0., 0., -1.
    other = res.copy()
    other[max(0, py-2):py+3, max(0, px-2):px+3] = -1
    if peak - float(other.max()) < .025:
        return 0., 0., -1.
    def quadratic(v0, v1, v2):
        curvature = v0 - 2 * v1 + v2
        return float(np.clip(.5 * (v0 - v2) / curvature, -.5, .5)) if curvature < -1e-7 else 0.
    dx = x0 + px - x + quadratic(res[py, px-1], res[py, px], res[py, px+1])
    dy = y0 + py - y + quadratic(res[py-1, px], res[py, px], res[py+1, px])
    return float(dx), float(dy), float(peak)


def _texture_score(features, x, y, box):
    fine, _, noise, valid, detail = features
    x, y = int(round(x)), int(round(y))
    if x < 0 or y < 0:
        return 0.
    region = fine[y:y+box, x:x+box]
    if region.shape != (box, box) or valid[y:y+box, x:x+box].mean() < .97:
        return 0.
    high = noise[y:y+box, x:x+box]
    noise_sigma = 1.4826 * np.median(np.abs(high - np.median(high)))
    contrast = float(region.std())
    if contrast <= max(.0002, .9 * float(noise_sigma)):
        return 0.
    # The weaker direction must carry detail too. A bright, straight shadow
    # edge alone gives little information along the edge.
    patch = detail[y:y+box, x:x+box]
    gx = patch[1:-1, 2:] - patch[1:-1, :-2]
    gy = patch[2:, 1:-1] - patch[:-2, 1:-1]
    xx, yy, xy = float(np.mean(gx*gx)), float(np.mean(gy*gy)), float(np.mean(gx*gy))
    weak = .5 * (xx + yy - math.hypot(xx-yy, 2*xy))
    if weak < .04 * (xx + yy):
        return 0.
    # Rank by band-pass signal-to-noise, with a penalty for directional
    # structure. Ranking by high-frequency energy would favor noisy patches.
    isotropy = math.sqrt(2 * max(0., weak) / max(xx + yy, 1.e-16))
    return contrast * isotropy / max(.0002, float(noise_sigma))


def _select_rois(ref, tgt, cx, cy, radius, box, count, search):
    h, w = ref.fine.shape
    buckets = [[] for _ in range(8)]
    step = max(box * 3 // 4, int(radius / 10))
    margin = search + 2

    def grid(center, length):
        # A bounded grid anchored at this disk, independent of image margins.
        origin = round(center - (box - 1) / 2)
        return [origin + i*step for i in range(-10, 11)
                if margin <= origin + i*step <= length - box - margin]

    # Round-robin angular sectors: one illuminated side must not monopolize
    # the evidence. No reference-centered mask is multiplied into the pixels.
    xs = grid(cx, w)
    for y in grid(cy, h):
        for x in xs:
            corners = [(x-cx, y-cy), (x+box-cx, y-cy),
                       (x-cx, y+box-cy), (x+box-cx, y+box-cy)]
            if max(math.hypot(a, b) for a, b in corners) > .88 * radius:
                continue
            quality = min(_texture_score(ref, x, y, box), _texture_score(tgt, x, y, box))
            if quality <= 0:
                continue
            sector = int((math.atan2(y+box/2-cy, x+box/2-cx) + math.pi) * 4 / math.pi) % 8
            buckets[sector].append((quality, x, y))
    for bucket in buckets:
        bucket.sort(reverse=True)
    selected = []
    while any(buckets) and len(selected) < count:
        for bucket in buckets:
            while bucket:
                _, x, y = bucket.pop(0)
                if all(abs(x-x2) >= box * .75 or abs(y-y2) >= box * .75 for x2, y2 in selected):
                    selected.append((x, y))
                    break
            if len(selected) >= count:
                break
    return selected


def _limb_matrix(geometry):
    # Symmetric map from unit disk to this frame's ellipse. Its angle is
    # immaterial for circles. Do not equate the two major-axis directions.
    a, b = geometry.axes
    s, c = math.sin(geometry.angle), math.cos(geometry.angle)
    basis = np.array([[c, -s], [s, c]])
    return (basis * [a, b]) @ basis.T


def _solve_motion(delta, tangent, weights):
    """Weighted fit of delta_i = center + angular_drift * tangent_i."""
    w = weights / weights.sum()
    mean_delta, mean_tangent = w @ delta, w @ tangent
    directions = tangent - mean_tangent
    denom = float(w @ np.sum(directions**2, axis=1))
    if denom < 1e-6:
        return None
    drift = float(w @ np.sum(directions * (delta - mean_delta), axis=1)) / denom
    return mean_delta - drift * mean_tangent, drift


def _ap_motion(vectors, coarse, detail, centers, scores, center, radius, shapes, min_inliers, info):
    """Only infer center motion inside the support of the matched APs.

    For a point p relative to the reference center, the displacement model
    is t + (T_target T_ref^-1 - I)p + angle * T_target J T_ref^-1 p.
    T comes from the two independent limb fits. The last term is the
    first-order effect of small field rotation. Neither term is rendered.
    """
    if len(vectors) < min_inliers:
        return None, '可靠纹理块不足'
    locations = np.asarray(centers) - center
    ref, tgt = shapes
    unit = np.linalg.solve(ref, locations.T).T
    shape_motion = unit @ tgt.T - locations
    tangent = np.column_stack((-unit[:, 1], unit[:, 0])) @ tgt.T / radius
    delta = np.asarray(vectors) - shape_motion
    quality = np.square(scores)
    weights = quality.copy()
    for _ in range(5):
        fit = _solve_motion(delta, tangent, weights)
        if fit is None:
            return None, '对齐点过于集中'
        shift, drift = fit
        residual = np.linalg.norm(delta - shift - drift * tangent, axis=1)
        weights = quality / np.maximum(1., residual / .3)
    keep = residual <= .65
    info['inliers'] = int(keep.sum())
    if keep.sum() < min_inliers or keep.mean() < .75:
        return None, '局部位移不一致，可能有形变或误匹配'
    points = locations[keep] / radius
    quadrants = (points[:, 0] >= 0).astype(int) + 2 * (points[:, 1] >= 0).astype(int)
    hull = cv2.convexHull(points.astype(np.float32))
    margin = cv2.pointPolygonTest(hull, (0., 0.), True)
    info['hull_margin_r'] = float(margin)
    if margin < .05 or len(np.unique(quadrants)) < 3 or np.min(np.ptp(points, axis=0)) < .6:
        # A one-sided AP set cannot reliably extrapolate the center at each
        # scale. It can still veto flow when the bands disagree locally.
        for band in (coarse, detail):
            difference = (np.asarray(band) - vectors)[keep]
            if np.linalg.norm(np.median(difference, axis=0)) > .22:
                return None, '不同尺度的地形位移不一致'
        info['coverage_insufficient'] = True
        return None, '共同纹理未充分围住月心'

    delta, tangent, weights = delta[keep], tangent[keep], weights[keep]
    shift, drift = _solve_motion(delta, tangent, weights)
    info['tangential_drift_at_radius_px'] = drift
    info['spread_px'] = float(np.max(np.linalg.norm(delta - shift - drift*tangent, axis=1)))
    if abs(drift) > max_tangential_drift(radius) or info['spread_px'] > .7:
        return None, '局部位移不一致或场旋过大'
    # Use exactly the same set of points at every scale. Large, moving
    # low-frequency patterns can masquerade as excellent terrain matches.
    for band in (coarse, detail):
        other, slope = _solve_motion((np.asarray(band) - shape_motion)[keep], tangent, weights)
        if np.linalg.norm(other - shift) > .22 or abs(slope - drift) > .45:
            return None, '不同尺度的地形位移不一致'

    # A bright region must not determine the entire correction. Refit the
    # translation AND rotation without each populated quadrant.
    changes = []
    for quadrant in np.unique(quadrants):
        use = quadrants != quadrant
        if use.sum() < 3:
            return None, '可用的独立区域不足'
        subset = _solve_motion(delta[use], tangent[use], weights[use])
        if subset is None:
            return None, '可用的独立区域不足'
        changes.append(float(np.linalg.norm(subset[0] - shift)))
    info['leave_out_px'] = max(changes)
    if max(changes) > .22:
        return None, '去掉单个象限后月心修正不稳定'
    info['mean_zncc'] = float(np.mean(np.asarray(scores)[keep]))
    return shift, ''


def _flow_motion(ref_gray, original_gray, limb_pair, shapes, centers, vectors, scores, min_inliers, info):
    """Check the dense lattice against independent limb and template evidence."""
    reference, target = limb_pair
    flow = {}
    displacement = estimate_flow(ref_gray, original_gray, reference, target, flow)
    info.update(flow)
    if displacement is None:
        return None, flow['reason']
    gradient = np.asarray(flow['gradient_px'])
    points = (np.asarray(centers) - reference.center) / reference.radius
    predicted = displacement + points @ gradient.T
    reason = check_field(gradient, shapes, reference.radius, predicted, vectors, min_inliers, info)
    if reason:
        return None, reason
    agree = np.linalg.norm(vectors - predicted, axis=1) <= .65
    info['mean_zncc'] = float(np.mean(np.asarray(scores)[agree]))
    return displacement, ''


def _limb_weight(magnitude, limit, instability):
    """Fade across the two acceptance boundaries using this pair alone."""
    floor = max(.04, instability)
    # Smoothstep over the upper quarter of the permitted range and the
    # margin just above the AP leave-out scatter. No clipping to a fixed shift.
    t = min(1., max(0., (limit - magnitude) / (.25 * limit)),
            max(0., (magnitude - floor) / floor))
    return t * t * (3. - 2. * t)


def refine_alignment_multi_roi(
    ref_gray, tgt_gray, cx, cy, r, n_rois=16, roi_size=128, search=12,
    base_shift=None, max_refine_delta_px=6.0, min_inliers=6, min_mean_zncc=.65,
    use_phasecorr=True, use_ecc=False, time_budget_sec=None, debug_cb=None,
    diagnostics=None, *, limb_pair=None, original_target_gray=None, reference_rotation_deg=None,
    color_pair=None,
):
    """Pairwise AP motion with optional independent limb measurements.

    The template inputs are limb-aligned. A verified reference_rotation_deg
    rotates the analysis reference into target axes for both AP and flow.
    This leaves the returned translation in the original target axes.
    Flow and the optional rim recheck use the original target raster.
    The single-axis trial additionally needs the two original color images.
    None denotes an unverified roll, disabling the diameter comparison.
    Return a target-to-reference
    correction matrix, supporting AP ZNCC, inlier count, and zero rotation. Rejection returns
    the residual baseline and zero quality. Legacy time_budget_sec is ignored:
    bounded ROI count, not machine speed, determines the evidence used.
    """
    info = diagnostics if diagnostics is not None else {}
    info.clear()
    info.update(accepted=False, method='ap', reason='', candidates=0, matched=0, inliers=0,
                phase_used=0, correction=[0., 0.], algorithm=TEXTURE_ALGORITHM)
    baseline = np.asarray(base_shift if base_shift is not None else (0., 0.), dtype=float)
    if baseline.shape != (2,) or not np.isfinite(baseline).all():
        raise ValueError('无效的微调回退位移')

    def finish(correction, reason='', score=0., count=0):
        info.update(accepted=not bool(reason), reason=reason,
                    correction=np.asarray(correction).tolist())
        if debug_cb is not None:
            debug_cb('[纹理微调] ' + (f'采用 correction=({correction[0]:.3f}, {correction[1]:.3f})px'
                                     if not reason else '保留月缘结果：' + reason))
        matrix = np.float32([[1, 0, correction[0]], [0, 1, correction[1]]])
        return matrix, float(score), int(count), 0.

    if use_ecc:
        raise ValueError('不支持 ECC；实验分支已统一为月面 AP 微调')
    if ref_gray.shape != tgt_gray.shape or ref_gray.ndim != 2:
        return finish(baseline, '参考图和目标图尺寸不一致')
    if not np.isfinite([cx, cy, r]).all() or r <= 0:
        return finish(baseline, '月盘几何参数无效')
    shapes = (np.eye(2) * r,) * 2
    original_ref_gray = ref_gray
    rotation = None
    info['reference_rotation_deg'] = 0.
    if limb_pair is not None:
        ref_fit, target_fit = limb_pair
        if ref_fit.reasons or target_fit.reasons:
            return finish(baseline, '月缘未通过独立检查')
        ref_shape = _limb_matrix(ref_fit)
        # Preserve subpixel sampling for angles the existing local model can
        # absorb. The chord length also handles near-180-degree rotations.
        edge_motion = 2 * r * abs(math.sin(math.radians(reference_rotation_deg or 0.) / 2))
        if edge_motion > max_tangential_drift(r):
            rotation = cv2.getRotationMatrix2D((float(cx), float(cy)), reference_rotation_deg, 1.)
            linear = rotation[:, :2]
            ref_shape = linear @ ref_shape @ linear.T
        shapes = (ref_shape, _limb_matrix(target_fit))
        change = float(np.linalg.norm(shapes[1] - shapes[0], ord=2))
        info['shape_change_px'] = change
        # The limb spread is a stability check, not a statistical error bar.
        # Reject conflict outright instead of clipping a dubious correction.
        instability = math.hypot(*(max(g.spread, g.shape_sensitivity) for g in limb_pair))
        max_refine_delta_px = min(max_refine_delta_px, 1.25, .30 + instability)
        if change > min(4., .02*r):
            return finish(baseline, '两张图的月缘形状差异过大')
    info['limit_px'] = float(max_refine_delta_px)
    if rotation is not None:
        # Rotate only the reference copy. LK still sees the unresampled target
        # and the independently fitted centers remain unchanged.
        ref_gray = cv2.warpAffine(ref_gray, rotation, ref_gray.shape[::-1], flags=cv2.INTER_LINEAR)
        info['reference_rotation_deg'] = float(reference_rotation_deg)
    ref, tgt = _prepare(ref_gray), _prepare(tgt_gray)
    if ref is None or tgt is None:
        return finish(baseline, '图像无有效动态范围')
    box = int(np.clip(roi_size, 48, 128))
    search = int(np.clip(search, 6, 18))
    rois = _select_rois(ref, tgt, cx, cy, r, box, int(np.clip(n_rois, 8, 24)), search)
    info['candidates'] = len(rois)
    min_inliers = max(6, min_inliers)
    if len(rois) < min_inliers:
        return finish(baseline, '双方可见的月面细节不足')
    vectors, centers, scores, coarse_vectors, detail_vectors = [], [], [], [], []
    window = cv2.createHanningWindow((box, box), cv2.CV_32F)
    for x, y in rois:
        ref_patch = ref.fine[y:y+box, x:x+box]
        dx, dy, score = _match_roi_zncc_local(ref_patch, tgt.fine, x, y, search)
        if score < min_mean_zncc or _texture_score(tgt, x+dx, y+dy, box) <= 0:
            continue
        dcx, dcy, coarse_score = _match_roi_zncc_local(ref.coarse[y:y+box, x:x+box], tgt.coarse, x, y, search)
        if coarse_score < min_mean_zncc or math.hypot(dx-dcx, dy-dcy) > .6:
            continue
        # Phase response is a separate gate, NEVER interchangeable with ZNCC.
        if use_phasecorr:
            ix, iy = int(round(dx)), int(round(dy))
            tp = _patch(tgt.fine, x+ix, y+iy, box, box)
            if tp is not None:
                rp = np.ascontiguousarray(ref_patch - ref_patch.mean())
                tp = np.ascontiguousarray(tp - tp.mean())
                (px, py), response = cv2.phaseCorrelate(rp, tp, window.copy())
                if (np.isfinite([px, py, response]).all() and response >= .3
                        and abs(px) <= 1. and abs(py) <= 1.):
                    phase_shift = np.array([ix+px, iy+py])
                    if np.linalg.norm(phase_shift - [dcx, dcy]) <= .6:
                        phase_patch = _patch(tgt.fine, x+phase_shift[0], y+phase_shift[1], box, box)
                        template_patch = _patch(tgt.fine, x+dx, y+dy, box, box)
                        if (phase_patch is not None and template_patch is not None
                                and _zncc(ref_patch, phase_patch) >= _zncc(ref_patch, template_patch)):
                            dx, dy = phase_shift
                            info['phase_used'] += 1
        sx, sy, detail_score = _match_roi_zncc_local(ref.detail[y:y+box, x:x+box], tgt.detail, x, y, search)
        if detail_score < .25 or math.hypot(dx-sx, dy-sy) > .6:
            continue
        matched = _patch(tgt.fine, x+dx, y+dy, box, box)
        if matched is None:
            continue
        # Reciprocity: the matched target patch must return to this location.
        back_x, back_y, back_score = _match_roi_zncc_local(matched, ref.fine, x, y, search)
        if back_score < min_mean_zncc or math.hypot(back_x, back_y) > .5:
            continue
        score = _zncc(ref_patch, matched)
        if score < min_mean_zncc:
            continue
        vectors.append((dx, dy))
        coarse_vectors.append((dcx, dcy))
        detail_vectors.append((sx, sy))
        centers.append((x+(box-1)/2, y+(box-1)/2))
        scores.append(score)

    info['matched'] = len(vectors)
    displacement, reason = _ap_motion(vectors, coarse_vectors, detail_vectors, centers, scores,
                                      (cx, cy), r, shapes, min_inliers, info)
    del ref, tgt
    # Coverage is the only retryable AP refusal. Never retry a conflicting
    # estimate, a shape rejection, or an out-of-budget correction.
    if info.get('coverage_insufficient') and limb_pair is not None and original_target_gray is not None:
        ap = {key: info.pop(key) for key in ('candidates', 'matched', 'inliers', 'hull_margin_r')}
        info.update(method='flow', ap=dict(ap, reason=reason))
        displacement, reason = _flow_motion(ref_gray, original_target_gray, limb_pair, shapes,
                                             centers, vectors, scores, min_inliers, info)
    if reason:
        return finish(baseline, reason)
    correction = -displacement  # Target displacement is NOT a target warp.
    info['proposed_px'] = correction.tolist()
    magnitude = float(np.linalg.norm(correction - baseline))
    if magnitude > max_refine_delta_px:
        # Discard the over-budget vector. Only remeasure the limb when
        # reliable orientation is available and the conflict is modest.
        reason = '纹理修正超出月缘允许范围'
        if (limb_pair is not None and original_target_gray is not None
                and reference_rotation_deg is not None and not np.any(baseline)
                and magnitude <= 1.25 and max_refine_delta_px > 0.):
            check = {}
            micro, why = recheck_limb(original_ref_gray, original_target_gray, limb_pair,
                                       reference_rotation_deg, correction, max_refine_delta_px, check)
            check.update(accepted=micro is not None, reason=why)
            info['limb_recheck'] = check
            if micro is not None:
                return finish(micro, score=info['mean_zncc'], count=info['inliers'])
            reason += '，' + why
            if check.get('axis_eligible') and color_pair is not None:
                trial = {}
                delta, why = recheck_axis((original_ref_gray, original_target_gray), color_pair,
                                          limb_pair, reference_rotation_deg, correction,
                                          info['leave_out_px'], check['estimates_px'], trial)
                trial.update(accepted=delta is not None, reason=why)
                info['axis_recheck'] = trial
                if delta is not None:
                    return finish(delta, score=info['mean_zncc'], count=info['inliers'])
                reason += '，' + why
        return finish(baseline, reason)
    if limb_pair is not None:
        if magnitude <= max(.04, info['leave_out_px']):
            return finish(baseline, '修正量过小或未超过分区波动')
        weight = _limb_weight(magnitude, max_refine_delta_px, info['leave_out_px'])
        info['weight'] = weight
        if magnitude * weight < .01:
            return finish(baseline, '接近月缘允许边界，剩余修正可忽略')
        # After tapering near the limb limit, a flow proposal can be smaller
        # than its own sector-to-sector scatter. Keep the limb in that case.
        if info['method'] == 'flow' and magnitude * weight <= info['leave_out_px']:
            return finish(baseline, '加权后的光流修正未超过分区波动')
        correction = baseline + weight * (correction - baseline)
    return finish(correction, score=info['mean_zncc'], count=info['inliers'])
