from bisect import bisect_right
from fractions import Fraction

import cv2
import numpy as np

from .media import read_detection_frames


def features(gray):
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    bright = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
    dark = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
    return cv2.max(bright, dark)


def candidates(detail):
    height, width = detail.shape
    binary = np.uint8(detail > 25) * 255
    groups = cv2.dilate(binary, np.ones((5, 11), np.uint8))
    contours, _ = cv2.findContours(groups, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    regions = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if not (14 <= w <= width * 0.46 and 8 <= h <= height * 0.17 and w * h <= width * height * 0.055):
            continue
        region = detail[y:y+h, x:x+w]
        density = np.mean(region > 25)
        if not 0.035 <= density <= 0.62:
            continue
        edge = min(x, y, width - x - w, height - y - h) / min(width, height)
        priority = min(1, 0.23 / max(edge, 0.01)) * min(1, np.percentile(region, 94) / 90)
        regions.append((priority, region.copy()))
    return sorted(regions, key=lambda item: item[0], reverse=True)[:5]


def locate(detail, patch, around=None):
    height, width = detail.shape
    ph, pw = patch.shape
    x, y, right, bottom = 0, 0, width, height
    if around is not None:
        px, py = around
        margin = max(14, min(pw, ph))
        x, y = max(0, px - margin), max(0, py - margin)
        right, bottom = min(width, px + pw + margin), min(height, py + ph + margin)
    scores = cv2.matchTemplate(detail[y:bottom, x:right], patch, cv2.TM_CCOEFF_NORMED)
    _, score, _, (px, py) = cv2.minMaxLoc(scores)
    return float(score), (px + x, py + y)


def learn(samples):
    best = None
    pool = []
    for detail in samples[:12]:
        pool.extend(candidates(detail))
    for prior, patch in pool:
        matches = [locate(detail, patch) for detail in samples]
        accepted = [(score, point) for score, point in matches if score >= 0.47]
        if len(accepted) < max(3, len(samples) * 0.50):
            continue
        points = np.array([point for _, point in accepted])
        spread = np.max(np.ptp(points, axis=0))
        # A repeating signature at distinct positions is stronger evidence than a
        # stationary graphic. Stationary candidates still need manual approval.
        motion_bonus = 0.10 if spread > max(18, patch.shape[1] // 2) else 0
        rank = (sum(score for score, _ in accepted) / len(samples)) * (0.85 + prior * 0.15) + motion_bonus
        if best is None or rank > best[0]:
            best = (rank, patch)
    return best[1] if best else None


def scale_box(point, patch, scale, meta):
    px, py = point
    h, w = patch.shape
    x, y = max(0, int(px / scale) - 2), max(0, int(py / scale) - 2)
    right = min(meta["width"], int((px + w) / scale + 2.99))
    bottom = min(meta["height"], int((py + h) / scale + 2.99))
    return [x, y, right - x, bottom - y]


def append_span(spans, index, box, confidence):
    if spans and spans[-1]["box"] == box and spans[-1]["confidence"] == confidence:
        spans[-1]["end"] = index + 1
    else:
        spans.append({"start": index, "end": index + 1, "box": box, "confidence": confidence, "strokes": []})


def nearby(a, b):
    return abs(a[0] - b[0]) <= max(6, a[2] * 0.15) and abs(a[1] - b[1]) <= max(6, a[3] * 0.2)


def extend_fades(spans, limit, cuts, faint, bridge_limit=None):
    if not limit:
        return spans, 0
    bridge_limit = limit if bridge_limit is None else bridge_limit
    result = []
    recovered = 0
    for index, span in enumerate(spans):
        start, end = span["start"], span["end"]
        if span["box"] is not None:
            result.append(span)
            continue
        before = spans[index - 1]["box"] if index else None
        after = spans[index + 1]["box"] if index + 1 < len(spans) else None
        start_scene = bisect_right(cuts, start - 1)
        end_scene = bisect_right(cuts, end)
        proposed = {}
        if before and after and end-start <= bridge_limit and start_scene == end_scene and nearby(before, after):
            for frame in range(start, end):
                proportion = (frame - start + 1) / (end - start + 1)
                proposed[frame] = [round(a + (b - a) * proportion) for a, b in zip(before, after)]
        elif not (before and after and not nearby(before, after)):
            edges = (
                (before, start_scene, range(start, min(end, start + limit))),
                (after, end_scene, range(end - 1, max(start, end - limit) - 1, -1)),
            )
            for box, scene, positions in edges:
                if box is None:
                    continue
                for frame in positions:
                    candidate = faint.get(frame)
                    if candidate is None or bisect_right(cuts, frame) != scene or not nearby(box, candidate):
                        break
                    proposed[frame] = candidate
        if not proposed:
            result.append(span)
            continue
        cursor = start
        for frame, candidate in sorted(proposed.items()):
            if frame > cursor:
                result.append({**span, "start": cursor, "end": frame})
            append_span(result, frame, candidate, "review")
            cursor = frame + 1
        if cursor < end:
            result.append({**span, "start": cursor})
        recovered += len(proposed)
    return result, recovered


def detect(path, meta, context, fade_seconds=None):
    total = meta["frames"]
    fps = float(Fraction(meta["fps"]))
    fade_enabled = fade_seconds is None or fade_seconds > 0
    bridge = round(fps * 0.25) if fade_seconds is None else None
    fade_limit = round(fps * (0.75 if fade_seconds is None else fade_seconds))
    scale = min(1, 432 / max(meta["width"], meta["height"]))
    size = (max(2, round(meta["width"] * scale)), max(2, round(meta["height"] * scale)))
    scale_x, scale_y = size[0] / meta["width"], size[1] / meta["height"]

    samples = []
    sample_frames = set(np.linspace(0, max(0, total - 1), min(18, total), dtype=int))
    for index, gray in enumerate(read_detection_frames(path, size, context)):
        if index in sample_frames:
            samples.append(features(gray))
        if index % 30 == 0:
            context.update(0.35 * index / total, "Sampling the video")
    patch = learn(samples)
    if patch is None:
        return {"track": [{"start": 0, "end": total, "box": None, "confidence": "missing", "strokes": []}],
                "automatic_coverage": 0, "fade_frames": 0, "warning": "No recurring watermark was found. Mark an area manually."}
    spans = []
    previous = None
    position = None
    cuts, faint = [], {}
    search_interval = max(1, round(fps / 5))
    for index, gray in enumerate(read_detection_frames(path, size, context)):
        detail = features(gray)
        cut = previous is not None and float(cv2.mean(cv2.absdiff(gray, previous))[0]) > 32
        if cut:
            cuts.append(index)
        score, point = locate(detail, patch, position) if position is not None and not cut else (0, None)
        if cut or score < 0.49 or index % search_interval == 0:
            global_score, global_point = locate(detail, patch)
            if global_score > score + 0.025 or point is None or score < 0.49:
                score, point = global_score, global_point
        box = None
        if score >= (0.28 if fade_enabled else 0.43):
            box = scale_box(point, patch, scale_x, meta)
            if scale_x != scale_y:
                y = max(0, int(point[1] / scale_y) - 2)
                box[1] = y
                box[3] = min(meta["height"], int((point[1] + patch.shape[0]) / scale_y + 2.99)) - y
        if score < 0.43:
            if box is not None:
                faint[index] = box
            box, confidence, position = None, "missing", None
        else:
            jumped = position is not None and max(abs(point[0] - position[0]), abs(point[1] - position[1])) > 12
            position = point
            confidence = "review" if score < 0.58 or cut or jumped else "proposed"
        append_span(spans, index, box, confidence)
        previous = gray
        if index % 15 == 0:
            context.update(0.35 + 0.65 * index / total, "Tracking the watermark")
    spans, recovered = extend_fades(spans, fade_limit, cuts, faint, bridge_limit=bridge)
    covered = sum(span["end"] - span["start"] for span in spans if span["box"])
    return {"track": spans, "automatic_coverage": covered / total, "fade_frames": recovered,
            "warning": "Review every proposed position. Missing intervals need a mark or an explicit skip."}
