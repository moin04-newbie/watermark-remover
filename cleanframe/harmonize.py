import cv2
import numpy as np


def match_surrounding_color(image, mask, bounds, fill):
    """Match low-frequency color offsets using evidence outside the mask."""
    left, top, right, bottom = bounds
    target = (slice(top, bottom), slice(left, right))
    outside = np.float32(mask == 0)
    known_weight = cv2.GaussianBlur(outside, (0, 0), 2.2)[target]
    surface = cv2.GaussianBlur(image.astype(np.float32) * outside[..., None], (0, 0), 2.2)[target]
    surface /= np.maximum(known_weight[..., None], 0.001)
    distance = cv2.distanceTransform(np.uint8(mask != 0), cv2.DIST_L2, 5)[target]
    inside = distance > 0
    boundary = inside & (distance <= 4) & (known_weight > 0.04)
    difference = surface - fill

    # Strong transitions can be real edges in the scene. They shouldn't steer
    # a global color change across the reconstructed area.
    reliable = boundary & (np.max(np.abs(difference), axis=-1) <= 55)
    if np.count_nonzero(reliable) < 16:
        return fill
    global_offset = np.median(difference[reliable], axis=0).clip(-28, 28)
    weights = reliable.astype(np.float32)
    h, w = weights.shape
    reduced = (max(1, (w + 3) // 4), max(1, (h + 3) // 4))
    local_weights = cv2.GaussianBlur(cv2.resize(weights, reduced, interpolation=cv2.INTER_AREA), (0, 0), 2.0)
    residual = (difference - global_offset).clip(-36, 36) * weights[..., None]
    local_sum = cv2.GaussianBlur(cv2.resize(residual, reduced, interpolation=cv2.INTER_AREA), (0, 0), 2.0)
    local_offset = cv2.resize(local_sum / np.maximum(local_weights[..., None], 0.025), (w, h))
    corrected = fill + global_offset + local_offset * np.exp(-distance[..., None] / 28)

    # Blend narrowly inward against the clean exterior estimate. No pixels
    # from the original masked area are blended back into the result.
    compatible_edge = np.max(np.abs(surface - corrected), axis=-1) < 55
    blend = np.where(compatible_edge & (known_weight > 0.04), np.clip(1 - distance / 5, 0, 1), 0)
    return np.rint((corrected * (1 - blend[..., None]) + surface * blend[..., None]).clip(0, 255)).astype(np.uint8)


def fit_solid_surface(mask, values, background, radius):
    """Estimate a gentle color gradient from samples of the underlying color."""
    height, width = mask.shape
    y, x = np.mgrid[:height, :width].astype(np.float32)
    x = 2 * x / max(1, width - 1) - 1
    y = 2 * y / max(1, height - 1) - 1
    active = mask != 0
    step = max(1, int(np.count_nonzero(background)) // 1500)
    sx, sy = x[active][background][::step], y[active][background][::step]
    observed = np.column_stack([channel[background][::step] for channel in values])
    median = np.median(observed, axis=0)
    if len(observed) < 24 or min(np.ptp(sx), np.ptp(sy)) < 0.4:
        return np.broadcast_to(median, (height, width, 3))
    centered = np.column_stack((sx - np.mean(sx), sy - np.mean(sy)))
    slopes, *_ = np.linalg.lstsq(centered, observed - observed.mean(axis=0), rcond=None)
    slopes = slopes.clip(-radius, radius)
    offset = np.median(observed - centered @ slopes, axis=0)
    return offset + (x - np.mean(sx))[..., None] * slopes[0] + (y - np.mean(sy))[..., None] * slopes[1]
