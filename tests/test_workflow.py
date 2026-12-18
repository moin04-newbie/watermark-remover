import hashlib
from pathlib import Path
import subprocess
import tempfile
import time
import unittest

import cv2
import numpy as np
from fastapi.testclient import TestClient
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from cleanframe import app as application
from cleanframe.detect import extend_fades
from cleanframe.harmonize import match_surrounding_color
from cleanframe.media import ffmpeg
from cleanframe.restore import apply_region, effective_mask, load_template, padded_track, prepare_repair, rasterize


def make_clip(path, size=(1280, 720), fps="30000/1001", frames=96, overlay=True, moving=True):
    width, height = size
    args = ffmpeg("-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}", "-r", fps, "-i", "-",
                  "-f", "lavfi", "-i", "sine=frequency=600:sample_rate=48000", "-map", "0:v", "-map", "1:a",
                  "-c:v", "libx264", "-threads", "4", "-preset", "ultrafast", "-crf", "19", "-pix_fmt", "yuv420p",
                  "-colorspace", "bt709", "-color_trc", "bt709", "-color_primaries", "bt709",
                  "-color_range", "tv", "-c:a", "aac", "-shortest", path)
    yy, xx = np.indices((height, width), dtype=np.int16)
    placements = []
    with subprocess.Popen(args, stdin=subprocess.PIPE, stderr=subprocess.PIPE) as child:
        for index in range(frames):
            frame = np.empty((height, width, 3), dtype=np.uint8)
            for channel in range(3):
                frame[..., channel] = ((xx // (11 + channel) + yy // 8 + index * (2 + channel)) % 130) + 40
            cv2.circle(frame, (width // 2 + index % 60, height // 2), 90, (35, 120, 130), -1)
            if overlay:
                x, y = (35, 75)
                if moving and index >= frames // 2:
                    x, y = width - 245, height - 72
                cv2.putText(frame, "CLEAN 24", (x, y), cv2.FONT_HERSHEY_SIMPLEX, 1.15, (240, 240, 240), 3, cv2.LINE_AA)
                placements.append((x, y - 27, 171, 31))
            child.stdin.write(frame)
        child.stdin.close()
        errors = child.stderr.read()
        if child.wait():
            raise RuntimeError(errors.decode())
    return placements


def iou(a, b):
    x, y, w, h = a
    xx, yy, ww, hh = b
    intersection = max(0, min(x+w, xx+ww) - max(x, xx)) * max(0, min(y+h, yy+hh) - max(y, yy))
    return intersection / (w*h + ww*hh - intersection)


class WorkflowTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.folder = Path(self.temp.name)
        application.ROOT = self.folder / "store"
        self.client = TestClient(application.app, headers={"x-cleanframe": "local"})
        self.client.__enter__()

    def tearDown(self):
        self.client.__exit__(None, None, None)
        self.temp.cleanup()

    def request(self, method, path, status=200, **kwargs):
        response = self.client.request(method, path, **kwargs)
        self.assertEqual(response.status_code, status, response.text[:1000])
        return response

    def upload(self, path):
        with path.open("rb") as handle:
            return self.request("POST", "/api/videos", 201, files={"file": (path.name, handle)}, data={"authorized": "true"}).json()

    def wait(self, job, status="complete"):
        timeout = time.monotonic() + 150
        while time.monotonic() < timeout:
            current = self.request("GET", f"/api/jobs/{job['id']}").json()
            if current["status"] not in {"queued", "running"}:
                self.assertEqual(current["status"], status, current)
                return current
            time.sleep(0.15)
        self.fail("Timed out waiting for local job")

    def test_moving_overlay_preview_and_lossless_export(self):
        path = self.folder / "moving.mp4"
        boxes = make_clip(path)
        original_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        media = self.upload(path)
        self.assertEqual(media["fps"], "30000/1001")
        response = self.request("GET", f"/api/videos/{media['id']}/playback", 206, headers={"range": "bytes=0-1023"})
        self.assertEqual(len(response.content), 1024)
        data = {"media_id": media["id"]}
        analysis = self.wait(self.request("POST", "/api/jobs/analysis", 202, json=data).json())
        track = analysis["result"]["track"]
        covered = sum(1 for span in track for index in range(span["start"], span["end"])
                      if span["box"] is not None and iou(span["box"], boxes[index]) > 0.25)
        self.assertGreaterEqual(covered / len(boxes), 0.95, str(track[:8]))
        settings = {**data, "track": track, "preset": "lossless"}
        preview = self.wait(self.request("POST", "/api/jobs/preview", 202, json={**settings, "start": 16, "seconds": 3}).json())
        self.request("POST", "/api/jobs", 409, json={**settings, "preset": "balanced", "approved_preview": preview["id"]})
        export = self.wait(self.request("POST", "/api/jobs", 202, json={**settings, "approved_preview": preview["id"]}).json())
        report = self.request("GET", f"/api/jobs/{export['id']}/report").json()
        self.assertTrue(report["unmasked_before_encoding_exact"])
        self.assertTrue(report["lossless_processed_pixel_match"])
        self.assertEqual(report["unmasked_samples_changed_after_encoding"], 0)
        self.assertTrue(report["audio"][0]["payload_matches_source"])
        self.assertEqual(report["frames"], len(boxes))
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), original_hash)
        archive_settings = {**settings, "preset": "archive"}
        archive_preview = self.wait(self.request("POST", "/api/jobs/preview", 202, json=archive_settings).json())
        archive = self.wait(self.request("POST", "/api/jobs", 202, json={
            **archive_settings, "approved_preview": archive_preview["id"],
        }).json())
        self.assertEqual(archive["extension"], ".mkv")
        self.assertTrue(archive["report"]["lossless_processed_pixel_match"])
        self.assertTrue(archive["report"]["audio"][0]["payload_matches_source"])

    def test_portrait_clip_without_overlay_and_cancellation(self):
        path = self.folder / "plain.mp4"
        make_clip(path, size=(720, 1280), fps="24", frames=80, overlay=False)
        media = self.upload(path)
        data = {"media_id": media["id"]}
        analysis = self.wait(self.request("POST", "/api/jobs/analysis", 202, json=data).json())
        self.assertEqual(analysis["result"]["automatic_coverage"], 0)
        job = self.request("POST", "/api/jobs/analysis", 202, json=data).json()
        self.request("POST", f"/api/jobs/{job['id']}/cancel")
        self.wait(job, "cancelled")
        self.assertFalse((application.ROOT / "jobs" / job["id"]).exists())

    def test_invalid_input_and_cross_origin(self):
        self.request("POST", "/api/videos", 422, files={"file": ("bad.mov", b"invalid")}, data={"authorized": "true"})
        self.request("POST", "/api/jobs/analysis", 403, headers={"origin": "https://example.com"}, json={})

    def test_variable_frame_rate_is_reported(self):
        clip = self.folder / "variable.mp4"
        subprocess.run(ffmpeg("-f", "lavfi", "-i", "testsrc2=size=640x360:rate=30",
                              "-vf", r"select=not(mod(n\,3))+not(mod(n\,7))",
                              "-t", "2", "-fps_mode", "vfr", "-c:v", "libx264", "-pix_fmt", "yuv420p", clip),
                       check=True, capture_output=True)
        with clip.open("rb") as handle:
            response = self.request("POST", "/api/videos", 422, files={"file": (clip.name, handle)}, data={"authorized": "true"})
        self.assertIn("Variable frame timing", response.json()["detail"])

    def test_non_square_pixels_keep_display_proportions(self):
        clip = self.folder / "anamorphic.mp4"
        subprocess.run(ffmpeg("-f", "lavfi", "-i", "testsrc2=size=720x480:rate=24", "-t", "1",
                              "-vf", "setsar=40/33", "-c:v", "libx264", "-pix_fmt", "yuv420p", clip),
                       check=True, capture_output=True)
        media = self.upload(clip)
        self.assertEqual(media["sar"], "40/33")
        settings = {
            "media_id": media["id"],
            "track": [{"start": 0, "end": media["frames"], "box": [24, 24, 80, 24]}],
        }
        for preset in ("lossless", "archive"):
            options = {**settings, "preset": preset}
            preview = self.wait(self.request("POST", "/api/jobs/preview", 202, json=options).json())
            self.assertEqual(preview["report"]["sar"], "40/33")
            export = self.wait(self.request("POST", "/api/jobs", 202, json={
                **options, "approved_preview": preview["id"],
            }).json())
            self.assertEqual(export["report"]["sar"], "40/33")

    def test_restart_marks_interrupted_job_and_removes_partial_export(self):
        from uuid import uuid4

        identifier = uuid4().hex
        application.put("jobs", {
            "id": identifier, "media_id": uuid4().hex, "kind": "export",
            "status": "running", "progress": 0.2, "detail": "Rendering frames",
        })
        partial = application.ROOT / "jobs" / identifier / "rendering.mp4"
        partial.parent.mkdir(parents=True)
        partial.write_bytes(b"unfinished")
        self.client.__exit__(None, None, None)
        self.client.__enter__()
        self.assertEqual(self.request("GET", f"/api/jobs/{identifier}").json()["status"], "interrupted")
        self.assertFalse(partial.exists())

    def test_inverse_and_exr_loading(self):
        import OpenEXR

        rgba = np.zeros((16, 16, 4), dtype=np.float32)
        rgba[..., :3] = 0.8
        rgba[..., 3] = 0.4
        path = self.folder / "test.exr"
        with OpenEXR.File({}, {"RGBA": rgba}) as image:
            image.write(str(path))
        template = load_template(path)
        np.testing.assert_allclose(template, rgba)
        meta = {"width": 32, "height": 32, "color": {"color_space": "bt709", "color_range": "pc"}}
        observation = np.full((48, 32), 128, dtype=np.uint8)
        observation[:32] = 64
        observation[8:24, 8:24] = round(64 * 0.60 + 0.8 * 255 * 0.40)
        selected = {"box": [8, 8, 16, 16], "strokes": []}
        corrected, _, _ = apply_region(observation, meta, selected, template)
        clean = np.full((16, 16), 64, np.uint8)
        before = observation[8:24, 8:24]
        after = corrected[8:24, 8:24]
        self.assertGreater(peak_signal_noise_ratio(clean, after, data_range=255),
                           peak_signal_noise_ratio(clean, before, data_range=255))
        self.assertGreater(structural_similarity(clean, after, data_range=255),
                           structural_similarity(clean, before, data_range=255))

    def test_padded_reconstruction_replaces_the_mark_preserving_unmasked_pixels(self):
        from cleanframe.neural import Reconstruction

        if not application.can_reconstruct():
            self.skipTest("Optional reconstruction model is not installed.")
        meta = {"width": 192, "height": 160, "color": {}}
        frame = np.full((240, 192), 128, np.uint8)
        frame[:160] = 72
        frame[26:44, 28:62] = 220
        track = [{"box": [30, 30, 30, 12], "strokes": []}]
        selected, = padded_track(track, 8, meta)
        self.assertEqual(selected["box"], [22, 22, 46, 28])
        model = Reconstruction()
        result, _, altered = apply_region(frame, meta, selected, reconstruct=model, check_unmasked=True)
        self.assertEqual(altered, 46 * 28)
        self.assertLess(abs(float(np.mean(result[26:44, 28:62])) - 72), 20)
        self.assertEqual(model.inferences, 1)
        apply_region(frame, meta, selected, reconstruct=model, check_unmasked=True)
        self.assertEqual(model.inferences, 1)

    def test_solid_fill_uses_dominant_background_instead_of_spreading_text(self):
        meta = {"width": 80, "height": 48, "color": {}}
        frame = np.full((72, 80), 128, np.uint8)
        frame[:48] = 214
        frame[12:26, 8:12] = 30
        frame[12:17, 8:24] = 30
        frame[22:26, 18:24] = 30
        span = {"box": [7, 10, 29, 18], "strokes": []}
        cleaned, _, _ = apply_region(frame, meta, span, flat=True, check_unmasked=True)
        np.testing.assert_equal(cleaned[:48], 214)

    def test_solid_fill_samples_outside_a_mask_full_of_overlay_color(self):
        meta = {"width": 80, "height": 48, "color": {}}
        frame = np.full((72, 80), 128, np.uint8)
        gradient = (120 + np.arange(80) // 4).astype(np.uint8)
        frame[:48] = gradient
        frame[13:29, 27:51] = 34
        span = {"box": [27, 13, 24, 16], "strokes": []}
        cleaned, _, _ = apply_region(frame, meta, span, flat=True, check_unmasked=True)
        expected = np.broadcast_to(gradient[27:51], (16, 24))
        np.testing.assert_allclose(cleaned[13:29, 27:51], expected, atol=2)

    def test_lettering_follows_strokes_and_can_complete_a_partially_selected_letter(self):
        meta = {"width": 128, "height": 80, "color": {}}
        clean = np.full((120, 128), 128, np.uint8)
        clean[:80] = 222
        clean[22:63, 4:124] = 172
        frame = clean.copy()
        frame[33:52, 27:31] = 40
        frame[33:37, 27:41] = 40
        frame[33:52, 56:60] = 45
        frame[33:38, 56:67] = 45
        span = {"box": [24, 33, 69, 16], "strokes": []}
        initial = rasterize(span, meta["width"], meta["height"])
        mask = effective_mask(frame, meta, initial, "lettering", 8)
        restored, _, edited = apply_region(frame, meta, span, prepared=mask, lettering=True, check_unmasked=True)
        self.assertGreater(edited, 100)
        self.assertLess(edited, 550)
        np.testing.assert_equal(restored[:80], clean[:80])

    def test_lettering_lossless_export_preserves_all_unmasked_samples(self):
        clip = self.folder / "lettering.mp4"
        subprocess.run(ffmpeg("-f", "lavfi", "-i", "color=c=yellow:size=320x240:rate=8",
                              "-vf", "drawbox=x=84:y=88:w=8:h=34:t=fill:color=black,"
                              "drawbox=x=84:y=88:w=28:h=7:t=fill:color=black",
                              "-t", "1", "-c:v", "libx264", "-pix_fmt", "yuv420p", clip),
                       check=True, capture_output=True)
        media = self.upload(clip)
        args = {"media_id": media["id"], "mode": "lettering", "padding": 8,
                "track": [{"start": 0, "end": media["frames"], "box": [80, 82, 40, 45]}]}
        preview = self.wait(self.request("POST", "/api/jobs/preview", 202, json=args).json())
        report = self.wait(self.request("POST", "/api/jobs", 202, json={
            **args, "approved_preview": preview["id"],
        }).json())["report"]
        self.assertGreater(report["edited_luma_samples"], 0)
        self.assertEqual(report["preset"], "lossless")
        self.assertEqual(report["unmasked_samples_changed_after_encoding"], 0)
        self.assertEqual(report["lettering_polarity"], "auto")
        self.assertEqual(report["lettering_frames"], {"dark": media["frames"], "light": 0})

    def test_light_lettering_repairs_bright_strokes_on_a_dark_surface(self):
        meta = {"width": 90, "height": 60, "color": {}}
        original = np.full((90, 90), 128, np.uint8)
        original[:60] = 44
        marked = original.copy()
        marked[17:43, 28:32] = 207
        marked[17:23, 28:47] = 207
        span = {"box": [24, 19, 30, 23], "strokes": []}
        prepared = rasterize(span, meta["width"], meta["height"])
        mask, polarity = prepare_repair(marked, meta, prepared, "lettering", 6, "auto")
        self.assertEqual(polarity, "light")
        restored, _, edited = apply_region(marked, meta, span, prepared=mask,
                                           lettering=True, polarity=polarity, check_unmasked=True)
        self.assertGreater(edited, 100)
        np.testing.assert_equal(restored, original)

    def test_fade_recovery_uses_faint_matches_and_stops_at_scene_cuts_and_jumps(self):
        def span(start, end, box):
            return {"start": start, "end": end, "box": box, "strokes": [],
                    "confidence": "proposed" if box else "missing"}

        here, shifted, there = [20, 50, 60, 20], [22, 50, 60, 20], [420, 50, 60, 20]
        track = [span(0, 5, None), span(5, 10, here), span(10, 12, None), span(12, 20, shifted),
                 span(20, 22, None), span(22, 27, there), span(27, 30, None)]
        result, recovered = extend_fades(track, 3, [27], {4: here, 3: here, 27: there})
        review = [frame for entry in result if entry["confidence"] == "review" for frame in range(entry["start"], entry["end"])]
        self.assertEqual(review, [3, 4, 10, 11])
        self.assertEqual(recovered, 4)
        self.assertEqual(extend_fades(track, 0, [], {}), (track, 0))
        self.assertEqual(extend_fades(track, 8, [27], {}, bridge_limit=1), (track, 0))

    def test_reconstruction_matches_surrounding_color_without_restoring_masked_text(self):
        original = np.empty((72, 88, 3), np.uint8)
        original[:] = [142, 116, 155]
        mask = np.zeros((72, 88), np.uint8)
        mask[16:56, 16:72] = 255
        original[mask != 0] = 250
        prediction = np.empty((40, 56, 3), np.float32)
        prediction[:] = [165, 98, 178]
        prediction[19:21, 26:30] += 12
        matching = match_surrounding_color(original, mask, (16, 16, 72, 56), prediction)
        np.testing.assert_allclose(matching[0, 15], [142, 116, 155], atol=2)
        np.testing.assert_allclose(matching[19, 28].astype(int) - matching[19, 23], [12, 12, 12], atol=2)


if __name__ == "__main__":
    unittest.main()
