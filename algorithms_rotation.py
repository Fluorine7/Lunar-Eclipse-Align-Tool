"""Measure image-plane lunar roll against one fixed reference.

The ellipse is normalized only in a small analysis copy. The output angle is
the correction to pass to OpenCV (positive counterclockwise), not the observed
motion of the target. No timestamps, sequential state or star positions enter.
"""
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.fft import irfft, rfft

from algorithms_refine import _limb_matrix


_RADIUS = 400
_STEPS = 1440
_RINGS = ((80, 180), (180, 260), (260, 340))
# Stop at 94% of the analysis radius, clear of the bright sky/limb boundary.
_OUTER_RINGS = ((260, 300), (300, 340), (340, 376))


@dataclass(frozen=True)
class _Polar:
    spectra: tuple
    reason: str = ''
    detail: np.ndarray | None = None
    mask: np.ndarray | None = None


def prepare_rotation(gray, geometry):
    """Prepare three independently scored annuli, reusable for the reference."""
    if (gray.ndim != 2 or geometry.reasons or min(geometry.axes) < 80 or
            not np.isfinite([*geometry.center, *geometry.axes, geometry.angle]).all()):
        return _Polar((), '月盘过小或几何参数不可靠')
    # A symmetric map removes foreshortening without rotating the major axis
    # to horizontal. In particular, a circle's arbitrary angle has no effect.
    linear = _limb_matrix(geometry) / _RADIUS
    inverse = np.column_stack((linear, geometry.center - linear @ [_RADIUS, _RADIUS]))
    side = 2 * _RADIUS
    disk = cv2.warpAffine(gray, inverse, (side, side),
                          flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    values = disk.astype(np.float32)
    low, high = np.percentile(values, (1., 99.5))
    if not np.isfinite([low, high]).all() or high <= low:
        return _Polar((), '月面缺少有效灰度变化')
    valid = np.isfinite(values) & (disk != 0)
    if np.issubdtype(gray.dtype, np.integer):
        valid &= disk < np.iinfo(gray.dtype).max
    values = (values - float(low)) * (255. / float(high - low))
    detail = cv2.GaussianBlur(values, (0, 0), 1.5) - cv2.GaussianBlur(values, (0, 0), 7.)
    rms = np.sqrt(cv2.GaussianBlur(detail**2, (0, 0), 11.))
    valid &= rms > 1.
    # Only score regions clear of clipped shadows, saturation and cut edges.
    good = cv2.boxFilter(valid.astype(np.float32), -1, (41, 41)) > .97
    if np.count_nonzero(good) < .06 * side**2:
        return _Polar((), '可辨认的月面地形不足')
    detail = np.clip(detail / np.maximum(rms, 1.), -3., 3.)
    mask = good.astype(np.float32)
    return _Polar(_spectra(detail, mask, _RINGS), detail=detail, mask=mask)


def _spectra(detail, mask, rings):
    phi = np.arange(_STEPS, dtype=np.float32) * (2*np.pi/_STEPS)
    spectra = []
    for first, last in rings:
        radius = np.arange(first, last, 2, dtype=np.float32)[:, None]
        mx = _RADIUS + radius * np.cos(phi)
        my = _RADIUS + radius * np.sin(phi)
        data = cv2.remap(detail, mx, my, cv2.INTER_LINEAR)
        use = cv2.remap(mask, mx, my, cv2.INTER_NEAREST)
        # Keep the mask separate. Each lag uses only its actual intersection
        # for the mean, variance and covariance of both images.
        spectra.append(rfft(np.stack((use, data*use, data*data*use)), axis=-1))
    return tuple(spectra)


def _angular_sums(ref, target):
    # As image y increases downwards, a positive target lag is clockwise
    # motion; the positive OpenCV correction undoes it.
    def cross(i, j):
        return np.sum(ref[i].conj() * target[j], axis=0)
    terms = (cross(0, 0), cross(1, 0), cross(0, 1), cross(2, 0), cross(0, 2), cross(1, 1))
    return irfft(np.stack(terms), n=_STEPS, axis=-1).astype(float)


def _wrap(angle):
    return float((angle + 180.) % 360. - 180.)


def _peak(sums, samples):
    count, sx, sy, sxx, syy, sxy = sums
    n = np.maximum(count, 1.)
    vx = np.maximum(0., sxx - sx*sx/n)
    vy = np.maximum(0., syy - sy*sy/n)
    denom = np.sqrt(vx*vy)
    usable = (count >= .18*samples) & (denom > .04*n)
    if not np.any(usable):
        return None
    score = np.divide(sxy - sx*sy/n, denom, out=np.full_like(n, -1.), where=usable)
    k = int(np.argmax(score))
    left, peak, right = score[(np.arange(-1, 2) + k) % _STEPS]
    curvature = left - 2*peak + right
    if curvature >= -1.e-6 or not usable[(k-1) % _STEPS] or not usable[(k+1) % _STEPS]:
        return None
    offset = .5 * (left - right) / curvature
    others = np.abs((np.arange(_STEPS) - k + _STEPS//2) % _STEPS - _STEPS//2) > _STEPS/90
    return dict(angle_deg=_wrap((k + offset) * 360. / _STEPS), score=float(peak),
                prominence=float(peak - score[others].max()),
                overlap=float(np.clip(count[k]/samples, 0., 1.)))


def _peaks(reference, target):
    terms = [_angular_sums(a, b) for a, b in zip(reference, target)]
    sizes = [s.shape[1] * _STEPS for s in reference]
    peak = _peak(np.sum(terms, axis=0), sum(sizes))
    return peak, [_peak(t, size) for t, size in zip(terms, sizes)]


def _reliable(p):
    return p and p['score'] >= .32 and p['prominence'] >= .10


def _confirm_weak_peak(reference, target, info):
    """Test a weak but unambiguous direction against coarser terrain."""
    peak, rings = info['peak'], info['rings']
    if peak and peak['overlap'] >= .25 and _reliable(peak) and peak['prominence'] >= .12:
        if not all(map(_reliable, rings)):
            return
        bands, evidence, method = _RINGS, [peak, *rings], 'denoised'
    elif (peak is None and rings[:2] == [None, None] and _reliable(rings[2])
          and rings[2]['score'] >= .38 and rings[2]['prominence'] >= .12):
        # With a black interior, the original outer ring can still yield a
        # seed. Require both its halves AND a previously unused outer arc.
        bands, evidence, method = _OUTER_RINGS, [rings[2]], 'outer'
    else:
        return
    # Recompute only for plausible weak matches. Blurring the original
    # pixels before masking could turn black or saturated pixels into votes.
    def coarse(image):
        detail = cv2.GaussianBlur(image.detail, (0, 0), 2.5)
        return _spectra(detail, image.mask, bands)

    candidate, checks = _peaks(coarse(reference), coarse(target))
    info['recheck'] = dict(method=method, peak=candidate, rings=checks)
    if (not candidate or candidate['score'] < .45 or candidate['overlap'] < .25
            or candidate['prominence'] < .15 or not all(map(_reliable, checks))):
        return
    angle = candidate['angle_deg']
    if all(abs(_wrap(p['angle_deg'] - angle)) <= .25 for p in evidence + checks):
        info.update(accepted=True, angle_deg=angle, reason='')


def estimate_rotation(reference, target):
    """Return a verified correction or an explicit translation-only fallback."""
    info = dict(accepted=False, angle_deg=0., reason=reference.reason or target.reason)
    if info['reason']:
        return info
    peak, rings = _peaks(reference.spectra, target.spectra)
    info.update(peak=peak, rings=rings)
    if peak is None or peak['score'] < .38 or peak['overlap'] < .25:
        info['reason'] = '共同地形或相关强度不足'
        _confirm_weak_peak(reference, target, info)
    elif peak['prominence'] < .12:
        info['reason'] = '存在多个相近的场旋候选角度'
    else:
        reliable = [p for p in rings if _reliable(p)]
        if len(reliable) < 2:
            info['reason'] = '能独立确认方向的月面环带不足'
        elif max(abs(_wrap(p['angle_deg'] - peak['angle_deg'])) for p in reliable) > .35:
            info['reason'] = '不同月面环带的场旋角度不一致'
        else:
            info.update(accepted=True, angle_deg=peak['angle_deg'])
    return info
