"""One interpolation step on one target axis, checked on rendered color rims."""
import cv2
import numpy as np

from algorithms_rim import WARP_STEP, estimate_diameters, measure_diameters, radial_grid


def _candidate(grays, pair, rotation, proposal, scatter, initial, info):
    # Reuse the zero-phase measurements. The AP magnitude is never applied.
    signs = np.sign(proposal)
    possible = np.abs(proposal) > max(WARP_STEP, scatter)
    samples = [np.asarray(initial)]
    for phase in (0., .25, .5, .75):
        if phase:
            estimate = estimate_diameters(*measure_diameters(*grays, pair, rotation, phase))
            if estimate is None:
                return None, '错开采样后共同月缘不足'
            samples.append(estimate)
        possible &= np.all(samples[-1] * signs > 0., axis=0)
        if not possible.any():
            return None, '没有与纹理方向持续一致的轴'

    mean = np.mean(samples, axis=(0, 1))
    info['mean_px'] = mean.tolist()
    # Below half a step, zero is closer. Do not choose between two axes
    # using the trial outcome: this is a confirmation, not a search.
    possible &= mean * signs >= WARP_STEP / 2
    if not possible.any():
        return None, '稳定分量不足半个插值步长'
    if possible.all():
        return None, '两个方向均有偏移，不能单独确认一轴'
    return np.where(possible, WARP_STEP * signs, 0.), ''


def _sample_rim(image, grid, shift):
    """Render small overlapping strips, never a full float color disk."""
    samples = np.empty((*grid.shape[:2], 4), np.float32)
    for start in range(0, len(grid), 32):
        cuts = grid[start:start + 32]
        origin = np.floor(cuts.min(axis=(0, 1))).astype(int)
        end = np.ceil(cuts.max(axis=(0, 1))).astype(int) + 2
        if shift is None:
            crop = image[origin[1]:end[1], origin[0]:end[0]]
        else:
            # Match the full output warp's float32 translation before
            # changing the destination origin in double precision.
            matrix = np.eye(2, 3)
            matrix[:, 2] = np.float32(shift) - origin
            crop = cv2.warpAffine(image, matrix, tuple(end - origin), flags=cv2.INTER_LANCZOS4)
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        bands = np.dstack((gray, crop[:, :, 2::-1]))
        samples[start:start + 32] = cv2.remap(bands.astype(np.float32, copy=False),
                                              (cuts - origin).astype(np.float32), None, cv2.INTER_LINEAR)
    return samples


def _profiles(image, grid, shift=None):
    """Opposite gradient peaks on the same grid for Y and the three colors."""
    p = _sample_rim(image, grid, shift)
    # At 1440 rays and 0.25 px per sample, smooth across 1.75 rays
    # and 1.5 radial pixels. Wrap only the angular dimension.
    p = cv2.GaussianBlur(np.pad(p, ((8, 8), (0, 0), (0, 0)), mode='wrap'),
                         (0, 0), 6., sigmaY=1.75)[8:-8]
    strength = p[:, :8].mean(axis=1) - p[:, -8:].mean(axis=1)
    gradient = p[:, :-2] - p[:, 2:]
    k = gradient.argmax(axis=1)
    rows, channels = np.indices(k.shape)
    j = np.clip(k, 1, gradient.shape[1] - 2)
    left, top, right = (gradient[rows, j + i, channels] for i in (-1, 0, 1))
    peak = (j + 1 - p.shape[1] // 2 + .5 * (left - right) /
            np.minimum(left - 2 * top + right, -1.e-7)) * .25
    floor = 1. if np.issubdtype(image.dtype, np.integer) else 1.e-7
    valid = ((k == j) & (np.abs(peak) < 2.5) & (top > .05 * strength)
             & (strength > np.maximum(floor, .05 * np.percentile(strength, 90, axis=0))))
    half = len(peak) // 2
    return (peak[:half] - peak[half:]) / 2, valid[:half] & valid[half:]


def _covered(indices):
    return (len(indices) >= 540
            and np.min(np.bincount(indices // 120, minlength=6)) >= 40
            and np.min(np.bincount(indices % 4, minlength=4)) >= 90)


def _verify(ref, before, after, info):
    # Compare identical diameters before/after. Every well-covered color can
    # veto a move, even if another channel dominates the grayscale image.
    valid = ref[1] & before[1] & after[1]
    errors = np.abs(np.stack((before[0], after[0])) - ref[0])
    bands = info['bands'] = {}
    usable = []
    for col, name in enumerate('YRGB'):
        idx = np.flatnonzero(valid[:, col])
        bands[name] = dict(diameters=len(idx))
        if _covered(idx):
            usable.append(col)
    if 0 not in usable or len(usable) < 3:
        return '试移后缺少灰度或两个可靠颜色通道'
    idx = np.flatnonzero(valid[:, usable].all(axis=1))
    info['common_diameters'] = len(idx)
    if not _covered(idx):
        return '试移后各通道共同可用的弧段不足'
    sectors = idx // 120
    for col in usable:
        stats = bands['YRGB'[col]]
        e = errors[:, idx, col]
        old, new = np.median(e, axis=1)

        def improved(mask):
            a, b = np.median(e[:, mask], axis=1)
            return int(b < a)

        stats.update(before_px=float(old), after_px=float(new),
                     gain=float(1. - new / old) if old > 0. else 0.,
                     grids=sum(improved(idx % 4 == j) for j in range(4)),
                     sectors=sum(improved(sectors != j) for j in range(6)))
    colors = [bands[k] for k in 'RGB' if 'gain' in bands[k]]
    gain = np.average([s['gain'] for s in colors], weights=[s['diameters'] for s in colors])
    info['color_gain'] = float(gain)
    if any(s['gain'] <= 0. or s['grids'] < 3 or s['sectors'] < 5 for s in [bands['Y'], *colors]):
        return '试移后通道或分弧改善不一致'
    if bands['Y']['gain'] < .02 or gain < .02:
        return '试移后灰度或加权彩色月缘改善不足 2%'
    return ''


def recheck_axis(grays, colors, pair, rotation, proposal, scatter, initial, info):
    """Validate one translation in target axes, independent of output roll."""
    delta, reason = _candidate(grays, pair, rotation, proposal, scatter, initial, info)
    if reason:
        return None, reason
    info['trial_px'] = delta.tolist()
    ref, target = colors
    # Keep the evaluation center fixed. Require the whole rim, radial cuts
    # and the Lanczos footprint to lie inside both source images.
    margin = int(np.ceil(max(*pair[0].axes, *pair[1].axes))) + 14
    for img, fit in zip(colors, pair):
        c = np.asarray(fit.center)
        if np.any(c < margin) or np.any(c + margin >= img.shape[1::-1]):
            return None, '月缘靠近画幅边界，无法完整试移'
    center = np.asarray(pair[0].center)
    angles = np.arange(1440) * (np.pi / 720.)

    def grid(fit, angle):
        rays = np.column_stack((np.cos(angle), np.sin(angle)))
        return radial_grid(fit, rays, center).astype(np.float32)

    reference = _profiles(ref, grid(pair[0], angles + np.radians(rotation)))
    target_grid = grid(pair[1], angles)
    shift = center - pair[1].center
    before = _profiles(target, target_grid, shift)
    after = _profiles(target, target_grid, shift + delta)
    reason = _verify(reference, before, after, info)
    return (None, reason) if reason else (delta, '')
