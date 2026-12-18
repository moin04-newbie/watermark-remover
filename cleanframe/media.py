import hashlib
import json
import subprocess
from contextlib import contextmanager
from fractions import Fraction

import numpy as np


def probe(path):
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-protocol_whitelist", "file", "-show_format", "-show_streams", "-of", "json", str(path)],
        capture_output=True, check=True, timeout=30,
    )
    return json.loads(result.stdout)


@contextmanager
def process(command, context=None, **kwargs):
    with subprocess.Popen(command, **kwargs) as child:
        try:
            if context:
                context.register(child)
            yield child
        finally:
            if child.poll() is None:
                child.kill()
            if context:
                context.unregister(child)


def timestamp_rows(path, context=None, output=False):
    command = [
        "ffprobe", "-v", "error", "-protocol_whitelist", "file", "-select_streams", "v:0",
        "-show_entries", "packet=pts", "-of", "csv=p=0", str(path),
    ]
    with process(command, context, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True) as child:
        values = []
        for line in child.stdout:
            if context:
                context.check()
            field = line.strip().split(",")[0]
            if field and field != "N/A":
                values.append(int(field))
        if child.wait() or not values:
            raise ValueError("Could not read " + ("output" if output else "source") + " frame timestamps.")
    return sorted(values)


def sample_aspect_ratio(video):
    raw = video.get("sample_aspect_ratio") or "1:1"
    if raw in {"0:1", "N/A"}:
        return Fraction(1)
    try:
        ratio = Fraction(raw.replace(":", "/"))
    except (ValueError, ZeroDivisionError):
        raise ValueError("The video has invalid pixel aspect-ratio metadata.") from None
    if ratio <= 0:
        raise ValueError("The video has invalid pixel aspect-ratio metadata.")
    return ratio


def inspect(path):
    data = probe(path)
    videos = [stream for stream in data["streams"] if stream["codec_type"] == "video"
              and not stream.get("disposition", {}).get("attached_pic")]
    if len(videos) != 1 or videos[0]["index"] != next(s["index"] for s in data["streams"] if s["codec_type"] == "video"):
        raise ValueError("Import a file with one video track and no leading cover-art track.")
    video = videos[0]
    width, height = video["width"], video["height"]
    if (not {"mp4", "mov"}.intersection(data["format"]["format_name"].split(","))
            or video["codec_name"] != "h264" or video["pix_fmt"] != "yuv420p"):
        raise ValueError("Use an MP4 or MOV with 8-bit H.264 video in yuv420p.")
    if max(width, height) > 1920 or min(width, height) < 2 or width % 2 or height % 2:
        raise ValueError("Use even frame dimensions up to 1920 pixels per side.")
    if video.get("field_order", "unknown") not in {"progressive", "unknown"}:
        raise ValueError("Interlaced video is outside the supported formats.")
    if video.get("color_transfer") in {"smpte2084", "arib-std-b67"} or video.get("color_primaries") == "bt2020":
        raise ValueError("Import an SDR clip. HDR and BT.2020 are outside the supported formats.")
    if any(float(side.get("rotation", 0)) % 360 for side in video.get("side_data_list", [])) or float(video.get("tags", {}).get("rotate", 0)) % 360:
        raise ValueError("Rotation metadata is outside the supported formats. Import a physically rotated portrait clip.")
    try:
        fps = Fraction(video.get("r_frame_rate", "0"))
        time_base = Fraction(video["time_base"])
    except (ValueError, ZeroDivisionError, KeyError):
        raise ValueError("The clip has invalid frame timing.") from None
    if not 1 <= fps <= 60:
        raise ValueError("Supported constant frame rates are 1 to 60 fps.")
    sar = sample_aspect_ratio(video)
    duration = float(data["format"].get("duration", 0))
    if not 0 < duration <= 1800:
        raise ValueError("Supported clips are up to 30 minutes long.")
    timestamps = timestamp_rows(path)
    first = timestamps[0]
    if len(set(timestamps)) != len(timestamps) or any(
        abs((pts - first) * time_base - Fraction(index, 1) / fps) > time_base
        for index, pts in enumerate(timestamps)
    ):
        raise ValueError("Variable frame timing is outside the supported formats. Import a constant-frame-rate clip.")
    audio = [stream for stream in data["streams"] if stream["codec_type"] == "audio"]
    return {
        "width": width, "height": height, "sar": str(sar), "fps": str(fps), "frames": len(timestamps),
        "duration": len(timestamps) / float(fps), "start": float(first * time_base),
        "codec": "h264", "pixel_format": "yuv420p", "audio": audio,
        "color": {key: video[key] for key in ("color_space", "color_range", "color_transfer", "color_primaries", "chroma_location")
                  if video.get(key) not in {None, "unknown", "unspecified"}},
    }


def ffmpeg(*options):
    return ["ffmpeg", "-hide_banner", "-nostdin", "-loglevel", "error", *map(str, options)]


def read_frames(path, meta, context, start=0, count=None):
    fps = Fraction(meta["fps"])
    width, height = meta["width"], meta["height"]
    size = width * height * 3 // 2
    options = ["-ss", f"{start / float(fps):.9f}"] if start else []
    limit = ["-frames:v", str(count)] if count is not None else []
    command = ffmpeg(*options, "-noautorotate", "-protocol_whitelist", "file", "-i", path, "-map", "0:v:0", *limit,
                     "-an", "-fps_mode", "passthrough", "-pix_fmt", "yuv420p", "-f", "rawvideo", "-")
    with process(command, context, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as child:
        while True:
            context.check()
            frame = child.stdout.read(size)
            if not frame:
                break
            if len(frame) != size:
                raise ValueError("Video decoding returned an incomplete frame.")
            yield np.frombuffer(frame, dtype=np.uint8).reshape(height * 3 // 2, width)
        context.check()
        if child.wait():
            raise ValueError("FFmpeg could not decode the video.")


def read_detection_frames(path, dimensions, context):
    width, height = dimensions
    # Work on the decoded luma plane directly and transfer only the scaled image.
    filters = f"extractplanes=y,scale={width}:{height}:flags=area"
    command = ffmpeg("-noautorotate", "-filter_threads", "2", "-protocol_whitelist", "file", "-i", path, "-map", "0:v:0",
                     "-vf", filters, "-an", "-fps_mode", "passthrough", "-pix_fmt", "gray", "-f", "rawvideo", "-")
    size = width * height
    with process(command, context, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as child:
        while True:
            context.check()
            frame = child.stdout.read(size)
            if not frame:
                break
            if len(frame) != size:
                raise ValueError("Detection received an incomplete frame.")
            yield np.frombuffer(frame, dtype=np.uint8).reshape(height, width)
        context.check()
        if child.wait():
            raise ValueError("FFmpeg could not decode frames for detection.")


def audio_hash(path, index, context):
    command = ffmpeg("-protocol_whitelist", "file", "-i", path, "-map", f"0:a:{index}", "-c", "copy", "-f", "hash", "-hash", "sha256", "-")
    with process(command, context, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as child:
        result, _ = child.communicate()
        context.check()
        if child.returncode:
            raise ValueError("Could not verify the audio stream payload.")
        return result.strip().decode()


def audio_timeline(path, index, time_base, video_start, context):
    command = ["ffprobe", "-v", "error", "-protocol_whitelist", "file", "-select_streams", f"a:{index}",
               "-show_entries", "packet=pts,duration", "-of", "json", str(path)]
    with process(command, context, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as child:
        output, _ = child.communicate()
        context.check()
        if child.returncode:
            raise ValueError("Could not verify the audio packet timing.")
    packets = sorted((int(packet["pts"]), int(packet.get("duration", 0)))
                     for packet in json.loads(output).get("packets", []) if packet.get("pts") not in {None, "N/A"})
    if not packets:
        raise ValueError("Audio has no presentation timestamps to verify.")
    base = Fraction(time_base)
    return ([float(pts * base) - video_start for pts, _ in packets],
            float((packets[-1][0] + packets[-1][1]) * base) - video_start)


def verify(path, source, meta, frames, context, preview=False):
    data = probe(path)
    video = next(stream for stream in data["streams"] if stream["codec_type"] == "video")
    if (video["width"], video["height"], video["pix_fmt"]) != (meta["width"], meta["height"], "yuv420p"):
        raise ValueError("Output dimensions or pixel format changed.")
    sar = sample_aspect_ratio(video)
    if sar != Fraction(meta.get("sar", "1")):
        raise ValueError("The export format did not preserve the source display proportions. Try a different export format.")
    if any(video.get(key) != value for key, value in meta["color"].items()):
        raise ValueError("Output color metadata differs from the input.")
    pts = timestamp_rows(path, context, output=True)
    base = Fraction(video["time_base"])
    fps = Fraction(meta["fps"])
    if len(pts) != frames or any(abs((point - pts[0]) * base - Fraction(i, 1) / fps) > base
                                 for i, point in enumerate(pts)):
        raise ValueError("Output failed frame count or timing verification.")
    command = ffmpeg("-xerror", "-protocol_whitelist", "file", "-i", path, "-map", "0:v:0", "-map", "0:a?", "-f", "null", "-")
    with process(command, context, stderr=subprocess.PIPE) as child:
        _, errors = child.communicate()
        context.check()
        if child.returncode:
            raise ValueError("Output failed decode verification: " + errors.decode(errors="replace")[-500:])
    output_audio = [stream for stream in data["streams"] if stream["codec_type"] == "audio"]
    audio = []
    if not preview:
        if len(output_audio) != len(meta["audio"]):
            raise ValueError("Output audio track count changed.")
        for index, (before, after) in enumerate(zip(meta["audio"], output_audio)):
            original_start = float(before.get("start_time", meta["start"])) - meta["start"]
            output_start = float(after.get("start_time", 0)) - float(pts[0] * base)
            if abs(output_start - original_start) > 0.05:
                raise ValueError("Output audio start differs from the original by more than 50 ms.")
            source_pts, source_end = audio_timeline(source, index, before["time_base"], meta["start"], context)
            export_pts, export_end = audio_timeline(path, index, after["time_base"], float(pts[0] * base), context)
            tail_shift = export_end - source_end
            if abs(tail_shift) > 0.05:
                raise ValueError("Output audio end differs from the original by more than 50 ms.")
            copied = before["codec_name"] == after["codec_name"] and audio_hash(source, index, context) == audio_hash(path, index, context)
            if meta.get("audio_treatment") == "copy":
                if not copied:
                    raise ValueError("Output failed audio stream-copy verification.")
                precision = max(float(Fraction(before["time_base"])), float(Fraction(after["time_base"])))
                if len(source_pts) != len(export_pts) or any(abs(a - b) > precision + 0.001 for a, b in zip(source_pts, export_pts)):
                    raise ValueError("Output did not preserve the original audio packet timestamps.")
            audio.append({"track": index + 1, "codec": after["codec_name"], "payload_matches_source": copied,
                          "shift_seconds": round(output_start - original_start, 6), "end_shift_seconds": round(tail_shift, 6)})
    return {"decoded": True, "frames": frames, "width": video["width"], "height": video["height"], "sar": str(sar),
            "rounding_tolerance_seconds": float(base), "audio": audio, "sha256": file_hash(path)}


def file_hash(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()
