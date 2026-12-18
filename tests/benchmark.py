"""Run the 30-second CPU benchmarks from the repository root."""

import json
from pathlib import Path
import sys
import tempfile
import threading
import time

import psutil

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cleanframe import app as application
from cleanframe.detect import detect
from cleanframe.media import inspect
from cleanframe.restore import render
from test_workflow import make_clip


class BenchmarkContext(application.JobContext):
    def update(self, progress, detail):
        self.check()


def benchmark(source, output):
    meta = inspect(source)
    root = psutil.Process()
    stop = threading.Event()
    peak = 0

    def measure():
        nonlocal peak
        while not stop.is_set():
            memory = 0
            for process in [root, *root.children(recursive=True)]:
                try:
                    memory += process.memory_info().rss
                except psutil.NoSuchProcess:
                    continue
            peak = max(peak, memory)
            stop.wait(0.10)

    monitor = threading.Thread(target=measure)
    monitor.start()
    context = BenchmarkContext({})
    try:
        start = time.perf_counter()
        analysis = detect(source, meta, context)
        elapsed_analysis = time.perf_counter() - start
        settings = {"track": analysis["track"], "preset": "balanced", "audio": "copy", "space": "encoded"}
        start = time.perf_counter()
        report = render(source, output, meta, settings, context)
        elapsed_render = time.perf_counter() - start
    finally:
        stop.set()
        monitor.join()
    return {
        "size": f"{meta['width']}x{meta['height']}",
        "frames": report["frames"],
        "detection_seconds": round(elapsed_analysis, 2),
        "render_and_verification_seconds": round(elapsed_render, 2),
        "end_to_end_fps": round(meta["frames"] / (elapsed_analysis + elapsed_render), 1),
        "peak_process_tree_mib": round(peak / 1024**2),
        "output_mib": round(output.stat().st_size / 1024**2, 2),
    }


def main():
    with tempfile.TemporaryDirectory() as temporary:
        folder = Path(temporary)
        for size in [(1280, 720), (1920, 1080)]:
            source = folder / "source.mp4"
            make_clip(source, size=size, fps="30", frames=900, moving=False)
            print(json.dumps(benchmark(source, folder / "export.mp4")), flush=True)


if __name__ == "__main__":
    main()
