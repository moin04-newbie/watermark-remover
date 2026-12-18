import cv2
import numpy as np


def infer_polarity(luma, bounds, selection):
    left, top, right, bottom = bounds
    margin = 6
    x, y = max(0, left - margin), max(0, top - margin)
    context = luma[y:bottom+margin, x:right+margin]
    target = (slice(top-y, bottom-y), slice(left-x, right-x))
    mask = np.zeros(context.shape, dtype=np.uint8)
    mask[target] = selection
    band = cv2.dilate(mask, np.ones((9, 9), np.uint8)) != 0
    surroundings = context[band & (mask == 0)]
    selected = context[mask != 0]
    brightness = np.median(surroundings) if surroundings.size else np.median(selected) if selected.size else 128
    return "dark" if brightness >= 128 else "light"


def lettering_mask(luma, bounds, selection, complete_strokes, polarity="dark"):
    """Select strokes against a locally contrasting background."""
    left, top, right, bottom = bounds
    margin = 22
    x, y = max(0, left - margin), max(0, top - margin)
    patch = luma[y:bottom+margin, x:right+margin]
    if polarity == "light":
        patch = cv2.bitwise_not(patch)
    target = (slice(top-y, bottom-y), slice(left-x, right-x))
    background = cv2.morphologyEx(patch, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (29, 29)))
    contrast = cv2.subtract(background, patch)[target]
    scope = selection != 0
    foreground = (patch[target] <= 135) & (contrast >= 38)
    if not complete_strokes:
        foreground &= scope
    count, labels, stats, _ = cv2.connectedComponentsWithStats(np.uint8(foreground), connectivity=8)
    accepted = np.zeros(count, dtype=np.uint8)
    overlap = np.bincount(labels[scope], minlength=count)
    height, width = selection.shape
    max_size = max(36, int(np.count_nonzero(scope) * 0.35))
    for index, (_, _, w, h, area) in enumerate(stats[1:], 1):
        long_border = (w > width * 0.55 and w > h * 8) or (h > height * 0.90 and h > w * 9)
        if 3 <= area <= max_size and overlap[index] >= max(2, area * 0.45) and not long_border:
            accepted[index] = 1
    core = accepted[labels]
    fringe = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    grown = (cv2.dilate(core, fringe) != 0) & (contrast >= 10)
    if not complete_strokes:
        grown &= scope
    return np.uint8(grown) * 255


def replace_strokes(plane, mask, x, y, support=None):
    """Fill narrow strokes from nearby measured background samples."""
    margin = 8
    top, left = max(0, y - margin), max(0, x - margin)
    height, width = mask.shape
    patch = plane[top:y+height+margin, left:x+width+margin]
    target = (slice(y-top, y-top+height), slice(x-left, x-left+width))
    fill = np.zeros(patch.shape, dtype=np.uint8)
    fill[target] = mask
    known = np.float32(fill == 0)
    if support is not None:
        known *= support(top, left, *patch.shape)
    pending = mask != 0
    values = patch.astype(np.float32) * known
    output = patch[target]
    for sigma in (2.0, 4.0, 8.0):
        weight = cv2.GaussianBlur(known, (0, 0), sigma)[target]
        sampled = pending & (weight >= 0.11)
        if np.any(sampled):
            value = cv2.GaussianBlur(values, (0, 0), sigma)[target]
            output[sampled] = np.uint8(np.rint(value[sampled] / weight[sampled]).clip(0, 255))
            pending[sampled] = False
        if not np.any(pending):
            break
    if np.any(pending):
        fallback = cv2.inpaint(np.ascontiguousarray(patch), fill, 3, cv2.INPAINT_NS)
        output[pending] = fallback[target][pending]
