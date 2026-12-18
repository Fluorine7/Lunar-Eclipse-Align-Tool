"""Subpixel rim corroboration for an otherwise sound, over-budget AP vector.

Measure the rim again on the two unwarped frames. The texture vector is a
directional veto only. Neither its length nor any other frame sets the shift.
"""
import cv2
import numpy as np

_STEP = .25  # radial sampling interval in pixels
_OFFSETS = np.arange(-8., 8. + _STEP, _STEP)
WARP_STEP = 1. / 32  # OpenCV interpolation table, in pixels


def radial_grid(geometry, directions, center):
    """Coordinates for radial cuts through this image's own ellipse."""
    c, s = np.cos(geometry.angle), np.sin(geometry.angle)
    local = directions @ np.array([[c, -s], [s, c]])
    radii = 1. / np.linalg.norm(local / geometry.axes, axis=1)
    return center + directions[:, None, :] * (radii[:, None] + _OFFSETS)[..., None]


def _opposite_edges(gray, geometry, directions):
    """Measure half-height and strongest descent about each fitted ellipse.

    A change of radius or ellipticity is even under a 180-degree reversal.
    Differencing opposite radial offsets cancels it while retaining translation.
    """
    offsets = _OFFSETS
    xy = radial_grid(geometry, directions, geometry.center)
    inside = np.all((xy >= 1) & (xy < np.array(gray.shape[::-1]) - 2), axis=(1, 2))
    # Use floating point interpolation even for an 8-bit source. Restrict
    # the conversion to the ellipse bounding box on full-resolution frames.
    start = np.maximum(0, np.floor(xy.min(axis=(0, 1))).astype(int) - 1)
    end = np.ceil(xy.max(axis=(0, 1))).astype(int) + 2
    crop = gray[start[1]:end[1], start[0]:end[0]]
    samples = cv2.remap(crop.astype(np.float32, copy=False), (xy - start).astype(np.float32),
                        None, cv2.INTER_LINEAR)
    # Wrap around the angular seam, without smoothing across the two ends
    # of the radial cut. Normalize each cut using its own sky and interior.
    profiles = cv2.GaussianBlur(np.pad(samples, ((8, 8), (0, 0)), mode='wrap'),
                                (1, 15), 0, sigmaY=1.5)[8:-8]
    sky = np.median(profiles[:, -9:], axis=1)
    contrast = np.median(profiles[:, :9], axis=1) - sky
    floor = 1. if np.issubdtype(gray.dtype, np.integer) else 1.e-7
    valid = inside & (contrast > max(floor, .05 * np.percentile(contrast, 90)))
    profiles = (profiles - sky[:, None]) / np.maximum(contrast[:, None], floor)

    # A linear crossing on a lightly filtered profile and a quadratic peak
    # on a broader derivative respond differently to blur and local lighting.
    mid = cv2.GaussianBlur(profiles, (17, 1), .5 / _STEP) - .5
    row = np.arange(len(directions))
    k = np.argmin(np.abs(mid[:, 20:-20]), axis=1) + 20
    slope = mid[row, k-1] - mid[row, k+1]
    crossing = offsets[k] + 2 * _STEP * mid[row, k] / np.maximum(.02, slope)
    valid &= (np.abs(crossing) < 2.5) & (slope > .045)

    blurred = cv2.GaussianBlur(profiles, (0, 1), 1.75 / _STEP)
    gradient = blurred[:, :-2] - blurred[:, 2:]
    j = np.argmax(gradient, axis=1)
    valid &= (j > 0) & (j < gradient.shape[1]-1)
    j = np.clip(j, 1, gradient.shape[1]-2)
    left, top, right = gradient[row, j-1], gradient[row, j], gradient[row, j+1]
    peak = offsets[j+1] + .5 * _STEP * (left - right) / np.minimum(-1.e-7, left - 2*top + right)
    valid &= (np.abs(peak) < 2.) & (top > .05)
    edges = np.column_stack((crossing, peak))
    half = len(edges) // 2
    return (edges[:half] - edges[half:]) / 2, valid[:half] & valid[half:]


def _estimate(directions, distances):
    """Robust first harmonic of two independent radial edge definitions."""
    estimates = []
    for data in distances.T:
        w = np.ones(len(data))
        for _ in range(6):
            shift = np.linalg.lstsq(w[:, None]*directions, w*data, rcond=None)[0]
            w = 1. / np.sqrt(1. + ((data - directions @ shift) / .25)**2)
        estimates.append(shift)
    return np.array(estimates)


def measure_diameters(reference, target, pair, reference_rotation_deg, phase=0.):
    """Measure corresponding diameters, optionally staggering the angular grid."""
    angles = (np.arange(720) + phase) * (np.pi / 360.)
    directions = np.column_stack((np.cos(angles), np.sin(angles)))
    # Map rays back to the original reference. Image y increases downwards.
    phi = angles + np.radians(reference_rotation_deg)
    ref_rays = np.column_stack((np.cos(phi), np.sin(phi)))
    ref, ref_ok = _opposite_edges(reference, pair[0], ref_rays)
    tgt, tgt_ok = _opposite_edges(target, pair[1], directions)
    keep = ref_ok & tgt_ok
    sectors = np.flatnonzero(keep) // 60
    return directions[:len(keep)][keep], (ref - tgt)[keep], sectors


def estimate_diameters(rays, residual, sectors):
    if len(sectors) < 270 or np.min(np.bincount(sectors, minlength=6)) < 20:
        return None
    return _estimate(rays, residual)


def recheck_limb(reference, target, pair, reference_rotation_deg, proposal, limit, info):
    """A new, independently bounded limb estimate in original target axes."""
    rays, residual, sectors = measure_diameters(reference, target, pair, reference_rotation_deg)
    info['diameters'] = len(sectors)
    estimates = estimate_diameters(rays, residual, sectors)
    if estimates is None:
        return None, '共同可用的对侧月缘不足'
    info['estimates_px'] = estimates.tolist()
    shift = estimates.mean(axis=0)
    length = float(np.linalg.norm(shift))
    if length < .04:
        info['axis_eligible'] = limit >= WARP_STEP
        return None, '月缘复测偏移过小'
    if length > .15:
        return None, '月缘复测偏移超出微调范围'
    axis = shift / length
    direction = proposal / np.linalg.norm(proposal)
    if (axis @ direction < .75 or np.min(estimates @ direction) <= 0.
            or np.linalg.norm(estimates[0] - estimates[1]) > length):
        return None, '两种月缘测量与纹理方向缺少一致性'

    # Drop opposite 30-degree arcs together, retaining diameter symmetry.
    subsets = []
    for sector in range(6):
        use = sectors != sector
        subsets.append(_estimate(rays[use], residual[use]).mean(axis=0))
    spread = float(np.sqrt(np.mean(np.sum((subsets - shift)**2, axis=1))))
    info['sector_rms_px'] = spread
    if spread >= length or np.min(subsets @ axis) <= 0.:
        return None, '去掉对侧弧段后月心修正不稳定'
    correction = shift * (length / (length + spread))
    size = np.linalg.norm(correction)
    if not WARP_STEP <= size <= min(.1, limit):
        info['axis_eligible'] = bool(size < WARP_STEP <= limit)
        return None, '加权后的月缘修正过小或超限'
    before = np.median(np.abs(residual), axis=0)
    after = np.median(np.abs(residual - (rays @ correction)[:, None]), axis=0)
    info.update(before_px=before.tolist(), after_px=after.tolist())
    # Tiny changes can reverse after interpolation or a different edge
    # definition. Require a relative margin in BOTH measurements.
    if np.any(before <= 0.) or np.any(after > .98 * before):
        return None, '两种月缘残差未同时改善至少 2%'
    return correction, ''
