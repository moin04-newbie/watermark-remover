from bisect import bisect_right
from fractions import Fraction
import hashlib
import subprocess

import cv2
import numpy as np

from .harmonize import fit_solid_surface, match_surrounding_color
from .lettering import infer_polarity, lettering_mask, replace_strokes
from .media import ffmpeg, process, read_frames, verify


PRESETS = {"balanced": 18, "maximum": 15, "lossless": 0, "archive": None}
RESTORATION_VERSION = {"inpaint": 1, "inverse": 1, "flat": 2, "reconstruct": 2, "lettering": 1}
PREVIEW_CRF = 10


def load_template(path):
    if path.suffix.lower() == ".exr":
        import OpenEXR

        with OpenEXR.File(str(path), header_only=True) as header:
            low, high = header.header()["dataWindow"]
            dimensions = high - low + 1
            if min(dimensions) < 1 or max(dimensions) > 2048:
                raise ValueError("Templates must be at most 2048 × 2048.")
        with OpenEXR.File(str(path)) as image:
            channels = image.channels()
            if "RGBA" not in channels:
                raise ValueError("Upload an EXR with RGBA channels.")
            rgba = channels["RGBA"].pixels.astype(np.float32)
    else:
        with path.open("rb") as handle:
            header = handle.read(24)
        if len(header) != 24 or header[:8] != b"\x89PNG\r\n\x1a\n" or header[12:16] != b"IHDR":
            raise ValueError("Upload a valid RGBA PNG.")
        if any(not 1 <= int.from_bytes(header[i:i+4], "big") <= 2048 for i in (16, 20)):
            raise ValueError("Templates must be at most 2048 × 2048.")
        pixels = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        if pixels is None or pixels.ndim != 3 or pixels.shape[2] != 4:
            raise ValueError("Upload a PNG with an alpha channel.")
        rgba = cv2.cvtColor(pixels, cv2.COLOR_BGRA2RGBA).astype(np.float32) / np.iinfo(pixels.dtype).max
    if not np.isfinite(rgba).all() or rgba.min() < 0 or rgba.max() > 1 or not np.any(rgba[..., 3] > 0):
        raise ValueError("Templates require normalized RGBA values and nonzero alpha.")
    return rgba


def rasterize(span, width, height):
    x, y, w, h = span["box"]
    left, top = x & ~1, y & ~1
    right, bottom = min(width, (x + w + 1) & ~1), min(height, (y + h + 1) & ~1)
    shape = (bottom - top, right - left)
    mask = np.zeros(shape, dtype=np.uint8)
    if not span["strokes"]:
        mask[y-top:y-top+h, x-left:x-left+w] = 255
    for stroke in span["strokes"]:
        radius = stroke["radius"]
        points = [(int(px) + x - left, int(py) + y - top) for px, py in stroke["points"]]
        cv2.circle(mask, points[0], radius, 255, -1)
        for a, b in zip(points, points[1:]):
            cv2.line(mask, a, b, 255, radius * 2)
    return (left, top, right, bottom), mask


def effective_mask(frame, meta, prepared, mode, lettering_padding=0, polarity="dark"):
    if prepared is None or mode != "lettering":
        return prepared
    bounds, selected = prepared
    if lettering_padding:
        left, top, right, bottom = bounds
        x, y = max(0, left - lettering_padding) & ~1, max(0, top - lettering_padding) & ~1
        end_x = min(meta["width"], (right + lettering_padding + 1) & ~1)
        end_y = min(meta["height"], (bottom + lettering_padding + 1) & ~1)
        expanded = np.zeros((end_y - y, end_x - x), dtype=np.uint8)
        expanded[top-y:bottom-y, left-x:right-x] = selected
        bounds, selected = (x, y, end_x, end_y), expanded
    return bounds, lettering_mask(frame[:meta["height"]], bounds, selected,
                                  complete_strokes=bool(lettering_padding), polarity=polarity)


def prepare_repair(frame, meta, prepared, mode, padding, polarity):
    if prepared is None or mode != "lettering":
        return prepared, polarity
    automatic = polarity == "auto"
    if automatic:
        polarity = infer_polarity(frame[:meta["height"]], *prepared)
    repair = effective_mask(frame, meta, prepared, mode, padding, polarity)
    if automatic and not np.any(repair[1]):
        opposite = "light" if polarity == "dark" else "dark"
        alternate = effective_mask(frame, meta, prepared, mode, padding, opposite)
        if np.any(alternate[1]):
            return alternate, opposite
    return repair, polarity


def chroma_mask(mask):
    return mask.reshape(mask.shape[0] // 2, 2, mask.shape[1] // 2, 2).max(axis=(1, 3))


def chroma_average(plane):
    return plane.reshape(plane.shape[0] // 2, 2, plane.shape[1] // 2, 2).mean(axis=(1, 3))


def patch_plane(plane, mask, x, y):
    padding = 12
    top, left = max(0, y - padding), max(0, x - padding)
    h, w = mask.shape
    region = plane[top:y+h+padding, left:x+w+padding]
    full_mask = np.zeros(region.shape, dtype=np.uint8)
    target = (slice(y-top, y-top+h), slice(x-left, x-left+w))
    full_mask[target] = mask
    restored = cv2.inpaint(np.ascontiguousarray(region), full_mask, 3, cv2.INPAINT_TELEA)
    np.copyto(region[target], restored[target], where=mask != 0)


def fill_flat_background(planes, mask, bounds):
    left, top, right, bottom = bounds
    height, width = planes[0].shape
    x, y = max(0, left - 16), max(0, top - 16)
    end_x, end_y = min(width, right + 16), min(height, bottom + 16)
    lum = planes[0][y:end_y, x:end_x]
    chroma = [plane[y//2:end_y//2, x//2:end_x//2] for plane in planes[1:]]
    target = (slice(top-y, bottom-y), slice(left-x, right-x))
    selected = np.zeros(lum.shape, dtype=np.uint8)
    selected[target] = mask
    distance = cv2.distanceTransform(np.uint8(selected == 0), cv2.DIST_L2, 5)
    surrounding = (distance > 2) & (distance < 15)
    if not np.any(surrounding):
        raise ValueError("Leave some surrounding background visible so CleanFrame can sample its color.")
    full_chroma = [plane.repeat(2, 0).repeat(2, 1) for plane in chroma]
    bins = (lum[surrounding] // 8).astype(np.int32) * 256
    bins += (full_chroma[0][surrounding] // 16).astype(np.int32) * 16 + full_chroma[1][surrounding] // 16
    dominant = np.bincount(bins, minlength=8192).argmax()
    centers = [dominant // 256 * 8 + 4, (dominant // 16 % 16) * 16 + 8, dominant % 16 * 16 + 8]
    values = [plane[surrounding] for plane in (lum, *full_chroma)]
    background = np.logical_and.reduce([
        np.abs(values_at_plane.astype(np.int16) - center) <= threshold
        for values_at_plane, center, threshold in zip(values, centers, (16, 20, 20))
    ])
    if background.mean() < 0.25:
        raise ValueError("The selection does not have a clear solid background. Try Reconstruct background (AI).")
    colors = fit_solid_surface(surrounding, values, background, radius=np.array([12, 6, 6]))
    active = selected != 0
    lum[active] = np.uint8(np.rint(colors[..., 0][active]).clip(0, 255))
    submask = chroma_mask(selected) != 0
    for index, plane in enumerate(chroma, start=1):
        current = plane.repeat(2, 0).repeat(2, 1).astype(np.float32)
        current[active] = colors[..., index][active]
        plane[submask] = np.uint8(np.rint(chroma_average(current)[submask]).clip(0, 255))


def color_coefficients(meta):
    color = meta["color"]
    y_offset, y_scale, c_scale = (0, 255, 255) if color.get("color_range") == "pc" else (16, 219, 224)
    kr, kb = (0.299, 0.114) if color.get("color_space") in {"smpte170m", "bt470bg"} else (0.2126, 0.0722)
    return y_offset, y_scale, c_scale, kr, 1 - kr - kb, kb


def patch_reconstruction(planes, mask, bounds, meta, reconstruct, token):
    yy, uu, vv = planes
    left, top, right, bottom = bounds
    height, width = mask.shape
    margin = max(48, min(128, max(height, width) // 3)) & ~1
    x, y = max(0, left - margin), max(0, top - margin)
    end_x, end_y = min(meta["width"], right + margin), min(meta["height"], bottom + margin)
    target = (slice(top, bottom), slice(left, right))
    context_chroma = (slice(y//2, end_y//2), slice(x//2, end_x//2))
    y_offset, y_scale, c_scale, kr, kg, kb = color_coefficients(meta)
    yp = (yy[y:end_y, x:end_x].astype(np.float32) - y_offset) / y_scale
    cb, cr = ((plane[context_chroma].repeat(2, 0).repeat(2, 1).astype(np.float32) - 128) / c_scale
              for plane in (uu, vv))
    r, b = yp + (2 - 2 * kr) * cr, yp + (2 - 2 * kb) * cb
    g = (yp - kr * r - kb * b) / kg
    rgb = np.uint8(np.rint(np.stack((r, g, b), axis=-1).clip(0, 1) * 255))
    context_mask = np.zeros(yp.shape, dtype=np.uint8)
    local = (left-x, top-y, right-x, bottom-y)
    pixels = (slice(local[1], local[3]), slice(local[0], local[2]))
    context_mask[pixels] = mask
    restored = reconstruct(rgb, context_mask, local, token, match_surrounding_color).astype(np.float32) / 255
    red, green, blue = restored.transpose(2, 0, 1)
    new_y = kr * red + kg * green + kb * blue
    active = mask != 0
    np.copyto(yy[target], np.uint8(np.rint(new_y * y_scale + y_offset).clip(0, 255)), where=active)
    for plane, existing, channel, coefficient in ((uu, cb, blue, kb), (vv, cr, red, kr)):
        chroma = existing[pixels]
        chroma[active] = (channel[active] - new_y[active]) / (2 - 2 * coefficient)
        target_uv = plane[top//2:bottom//2, left//2:right//2]
        np.copyto(target_uv, np.uint8(np.rint(chroma_average(chroma) * c_scale + 128).clip(0, 255)),
                  where=chroma_mask(mask) != 0)


def inverse(planes, mask, bounds, span, template, meta, space):
    left, top, right, bottom = bounds
    x, y, w, h = span["box"]
    rgba = np.zeros((*mask.shape, 4), np.float32)
    rgba[y-top:y-top+h, x-left:x-left+w] = cv2.resize(template, (w, h), interpolation=cv2.INTER_LINEAR)
    alpha = rgba[..., 3]
    active = (mask > 0) & (alpha > 0.003)
    if not np.any(active):
        raise ValueError("The mask does not overlap any visible template pixels.")
    if np.any(alpha[active] > 0.85):
        raise ValueError("Template opacity is too high for stable inverse blending. Use inpainting for this area.")
    yy, uu, vv = planes
    luma = yy[top:bottom, left:right]
    chroma = (slice(top//2, bottom//2), slice(left//2, right//2))
    u, v = uu[chroma], vv[chroma]
    color = meta["color"]
    y_offset, y_scale, c_scale, kr, kg, kb = color_coefficients(meta)
    yp = (luma.astype(np.float32) - y_offset) / y_scale
    cb = (u.repeat(2, 0).repeat(2, 1).astype(np.float32) - 128) / c_scale
    cr = (v.repeat(2, 0).repeat(2, 1).astype(np.float32) - 128) / c_scale
    r = yp + (2 - 2 * kr) * cr
    b = yp + (2 - 2 * kb) * cb
    g = (yp - kr * r - kb * b) / kg
    observed = np.stack((r, g, b), axis=-1)[active]
    if space == "linear":
        if color.get("color_transfer") == "iec61966-2-1":
            edge, slope, offset, gain, gamma = 0.0031308, 12.92, 0.055, 1.055, 1 / 2.4
        elif color.get("color_transfer") in {None, "bt709", "smpte170m"}:
            edge, slope, offset, gain, gamma = 0.018, 4.5, 0.099, 1.099, 0.45
        else:
            raise ValueError("Linear blending requires BT.709 or sRGB transfer characteristics.")
        observed = np.where(observed < edge * slope, observed / slope,
                            (np.maximum(0, observed + offset) / gain) ** (1 / gamma))
    a = alpha[active, None]
    restored = (observed - rgba[active, :3] * a) / (1 - a)
    clipped = int(np.count_nonzero(np.any((restored < 0) | (restored > 1), axis=1)))
    restored = restored.clip(0, 1)
    if space == "linear":
        restored = np.where(restored < edge, restored * slope, gain * restored ** gamma - offset)
    red, green, blue = restored.T
    new_y = kr * red + kg * green + kb * blue
    luma[active] = np.rint(new_y * y_scale + y_offset).clip(0, 255).astype(np.uint8)
    cb[active] = (blue - new_y) / (2 - 2 * kb)
    cr[active] = (red - new_y) / (2 - 2 * kr)
    affected = chroma_mask(active) > 0
    u[affected] = np.rint(chroma_average(cb)[affected] * c_scale + 128).clip(0, 255).astype(np.uint8)
    v[affected] = np.rint(chroma_average(cr)[affected] * c_scale + 128).clip(0, 255).astype(np.uint8)
    return clipped, int(np.count_nonzero(active))


def apply_region(frame, meta, span, template=None, space="encoded", prepared=None, check_unmasked=False, reconstruct=None, flat=False,
                 lettering=False, polarity="dark"):
    width, height = meta["width"], meta["height"]
    bounds, mask = prepared if prepared is not None else rasterize(span, width, height)
    left, top, _, _ = bounds
    result = frame.copy()
    yy, uu, vv = planes_of(result, meta)
    if template is not None:
        clipped, pixels = inverse((yy, uu, vv), mask, bounds, span, template, meta, space)
    elif reconstruct is not None:
        patch_reconstruction((yy, uu, vv), mask, bounds, meta, reconstruct, span)
        clipped, pixels = 0, int(np.count_nonzero(mask))
    elif flat:
        fill_flat_background((yy, uu, vv), mask, bounds)
        clipped, pixels = 0, int(np.count_nonzero(mask))
    elif lettering:
        if not np.any(mask):
            return frame, 0, 0
        original_luma = frame[:height]

        def background_luma(y, x, h, w):
            region = original_luma[y:y+h, x:x+w]
            return region > 135 if polarity == "dark" else region < 120

        def background_chroma(y, x, h, w):
            return chroma_mask(np.uint8(background_luma(y*2, x*2, h*2, w*2)))

        replace_strokes(yy, mask, left, top, background_luma)
        submask = chroma_mask(mask)
        replace_strokes(uu, submask, left // 2, top // 2, background_chroma)
        replace_strokes(vv, submask, left // 2, top // 2, background_chroma)
        clipped, pixels = 0, int(np.count_nonzero(mask))
    else:
        patch_plane(yy, mask, left, top)
        submask = chroma_mask(mask)
        patch_plane(uu, submask, left // 2, top // 2)
        patch_plane(vv, submask, left // 2, top // 2)
        clipped, pixels = 0, int(np.count_nonzero(mask))
    if check_unmasked:
        for difference in unmasked_differences(frame, result, meta, (bounds, mask)):
            if cv2.countNonZero(difference):
                raise ValueError("Processing modified pixels outside the mask.")
    return result, clipped, pixels


def planes_of(frame, meta):
    width, height = meta["width"], meta["height"]
    flat = frame.reshape(-1)
    y_size = height * width
    uv_size = y_size // 4
    return (flat[:y_size].reshape(height, width), flat[y_size:y_size+uv_size].reshape(height//2, width//2),
            flat[y_size+uv_size:].reshape(height//2, width//2))


def span_at(track, starts, index):
    candidate = bisect_right(starts, index) - 1
    if candidate >= 0 and index < track[candidate]["end"] and track[candidate]["box"] is not None:
        return track[candidate]
    return None


def padded_track(track, padding, meta):
    if not padding:
        return track
    result = []
    for span in track:
        if not span["box"] or span["strokes"]:
            result.append(span)
            continue
        x, y, w, h = span["box"]
        left, top = max(0, x - padding), max(0, y - padding)
        right, bottom = min(meta["width"], x + w + padding), min(meta["height"], y + h + padding)
        result.append({**span, "box": [left, top, right - left, bottom - top]})
    return result


def color_options(meta):
    flags = {"color_space": "-colorspace", "color_range": "-color_range",
             "color_transfer": "-color_trc", "color_primaries": "-color_primaries", "chroma_location": "-chroma_sample_location"}
    return [part for key, value in meta["color"].items() for part in (flags[key], value)]


def unmasked_differences(original, other, meta, prepared):
    if prepared is not None:
        (left, top, right, bottom), mask = prepared
        submask = chroma_mask(mask)
    for index, (before, after) in enumerate(zip(planes_of(original, meta), planes_of(other, meta))):
        diff = cv2.absdiff(before, after)
        if prepared is not None:
            factor, excluded = (1, mask) if index == 0 else (2, submask)
            target = (slice(top//factor, bottom//factor), slice(left//factor, right//factor))
            diff[target][excluded != 0] = 0
        yield diff


def compare_export(output, source, meta, track, start, count, context, processed_digest, mode, lettering_padding, polarity):
    source_frames = read_frames(source, meta, context, start, count)
    exported_frames = read_frames(output, meta, context, 0, count)
    starts = [entry["start"] for entry in track]
    changed = 0
    absolute_difference = 0
    verified = 0
    decoded_hash = hashlib.sha256()
    previous_span, prepared = None, None
    for index, (original, exported) in enumerate(zip(source_frames, exported_frames, strict=True), start):
        span = span_at(track, starts, index)
        if span is not previous_span:
            prepared = None if span is None else rasterize(span, meta["width"], meta["height"])
        previous_span = span
        if processed_digest is not None:
            decoded_hash.update(exported)
        amount = lettering_padding if span and not span["strokes"] else 0
        current_mask, _ = prepare_repair(original, meta, prepared, mode, amount, polarity)
        for diff in unmasked_differences(original, exported, meta, current_mask):
            changed += cv2.countNonZero(diff)
            absolute_difference += round(cv2.sumElems(diff)[0])
        verified += 1
        if index % 30 == 0:
            context.update(0.87 + 0.12 * verified / count, "Checking unmasked pixels")
    if verified != count:
        raise ValueError("Could not verify all output pixels.")
    result = {"unmasked_before_encoding_exact": True, "unmasked_samples_changed_after_encoding": changed,
              "unmasked_absolute_sample_difference_after_encoding": absolute_difference}
    if processed_digest is not None:
        if decoded_hash.digest() != processed_digest:
            raise ValueError("Lossless output differs from the processed frames.")
        result["lossless_processed_pixel_match"] = True
    return result


def render(source, output, meta, settings, context, template=None, start=0, count=None, preview=False):
    count = meta["frames"] if count is None else count
    mode = settings.get("mode", "inpaint")
    reconstruct = None
    if mode == "reconstruct":
        from .neural import Reconstruction

        context.update(0, "Loading the reconstruction model")
        reconstruct = Reconstruction()
    padding = settings.get("padding", 0) if mode != "inverse" else 0
    lettering_padding = padding if mode == "lettering" else 0
    polarity = settings.get("lettering_polarity", "auto")
    track = padded_track(settings["track"], padding, meta) if mode != "lettering" else settings["track"]
    starts = [span["start"] for span in track]
    preset = "balanced" if preview else settings["preset"]
    if preset == "archive":
        encoding = ["-c:v", "ffv1", "-level", "3"]
    else:
        encoding = ["-c:v", "libx264", "-preset", "veryfast" if preview else "fast", "-crf", PREVIEW_CRF if preview else PRESETS[preset],
                    "-movflags", "+faststart"]
    mapping = ["-map", "0:v:0", "-an"]
    inputs = []
    convert = settings.get("audio") == "convert"
    if not preview and meta["audio"]:
        inputs = ["-itsoffset", f"{-meta['start']:.9f}", "-protocol_whitelist", "file", "-i", source]
        mapping = ["-map", "0:v:0", "-map", "1:a", "-c:a", "aac" if convert else "copy"]
        if convert:
            mapping += ["-b:a", "192k"]
    sar = meta.get("sar", "1")
    command = ffmpeg("-y", "-copyts", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s",
                     f"{meta['width']}x{meta['height']}", "-r", meta["fps"], *color_options(meta), "-i", "-", *inputs, *mapping,
                     "-map_metadata", "-1", "-vf", f"setsar=sar={sar}:max=65535", *encoding, "-pix_fmt", "yuv420p", *color_options(meta),
                     "-fps_mode", "passthrough", "-avoid_negative_ts", "disabled", output)
    clipped = edited = frame_count = 0
    lettering_frames = {"dark": 0, "light": 0}
    processed_hash = hashlib.sha256()
    error_log = output.with_suffix(".ffmpeg.log")
    try:
        with error_log.open("w+b") as errors, process(command, context, stdin=subprocess.PIPE, stderr=errors) as encoder:
            previous_span, prepared = None, None
            for index, frame in enumerate(read_frames(source, meta, context, start, count), start):
                span = span_at(track, starts, index)
                if span is not None:
                    if span is not previous_span:
                        prepared = rasterize(span, meta["width"], meta["height"])
                    amount = lettering_padding if not span["strokes"] else 0
                    current_mask, detected_polarity = prepare_repair(frame, meta, prepared, mode, amount, polarity)
                    frame, bad, pixels = apply_region(frame, meta, span, template, settings["space"], current_mask,
                                                      check_unmasked=True, reconstruct=reconstruct, flat=mode == "flat",
                                                      lettering=mode == "lettering", polarity=detected_polarity)
                    if mode == "lettering" and pixels:
                        lettering_frames[detected_polarity] += 1
                    clipped += bad
                    edited += pixels
                previous_span = span
                try:
                    encoder.stdin.write(frame)
                except OSError:
                    context.check()
                    errors.seek(0)
                    raise ValueError("FFmpeg export failed: " + errors.read(2000).decode(errors="replace")) from None
                if preset in {"lossless", "archive"}:
                    processed_hash.update(frame)
                frame_count += 1
                if frame_count % 15 == 0:
                    context.update(0.75 * frame_count / count, "Rendering frames")
            encoder.stdin.close()
            code = encoder.wait()
            context.check()
            if code:
                errors.seek(0)
                raise ValueError("FFmpeg export failed: " + errors.read(2000).decode(errors="replace"))
    finally:
        error_log.unlink(missing_ok=True)
    if frame_count != count:
        raise ValueError(f"Decoded {frame_count} frames, expected {count}.")
    if edited == 0:
        if mode == "lettering":
            raise ValueError("No contrasting lettering was found in the selected area. Adjust the box or try another cleanup method.")
        raise ValueError("This range has no selected watermark pixels. Move the preview or adjust the track.")
    context.update(0.78, "Verifying timing and audio")
    result = verify(output, source, {**meta, "audio_treatment": "convert" if convert else "copy"}, count, context, preview)
    digest = processed_hash.digest() if preset in {"lossless", "archive"} else None
    result.update(compare_export(output, source, meta, track, start, count, context, digest, mode, lettering_padding, polarity))
    if mode == "lettering":
        result["lettering_polarity"] = polarity
        result["lettering_frames"] = lettering_frames
    return {**result, "preset": "high-quality preview" if preview else preset, "mode": mode,
            "restoration_version": RESTORATION_VERSION[mode], "padding_pixels": padding,
            "reconstruction_runs": reconstruct.inferences if reconstruct else 0,
            "start_frame": start, "edited_luma_samples": edited,
            "clipped_restoration_pixels": clipped, "audio_treatment": "none" if preview or not meta["audio"] else settings["audio"],
            "warning": "Review the result for residual watermark, seams and flicker."}
