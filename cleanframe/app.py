import json
from importlib.util import find_spec
import logging
import os
import shutil
import sqlite3
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager, contextmanager
from fractions import Fraction
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit
from uuid import UUID, uuid4

import cv2
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .detect import detect
from .media import ffmpeg, inspect
from .neural import MODEL_PATH
from .restore import RESTORATION_VERSION, load_template, render


PROJECT = Path(__file__).resolve().parent.parent
ROOT = Path(os.environ.get("CLEANFRAME_DATA", PROJECT / ".cleanframe")).resolve()
WEB = PROJECT / "web" / "out"
LIMIT = int(os.environ.get("CLEANFRAME_STORAGE_GIB", "20")) * 1024**3
MAX_UPLOAD = 2 * 1024**3
WORKERS = min(2, max(1, int(os.environ.get("CLEANFRAME_WORKERS", "1"))))
ACTIVE = {}
ACTIVE_LOCK = threading.Lock()
FILE_LOCK = threading.Lock()
LOGGER = logging.getLogger(__name__)
cv2.setNumThreads(2)


@contextmanager
def database():
    connection = sqlite3.connect(ROOT / "jobs.sqlite3", timeout=15)
    connection.row_factory = sqlite3.Row
    try:
        yield connection
    finally:
        connection.close()


def get(table, identifier):
    with database() as db:
        row = db.execute(f"SELECT * FROM {table} WHERE id = ?", (str(identifier),)).fetchone()
    if not row:
        raise HTTPException(404, "Local item not found.")
    return json.loads(row["data"])


def put(table, record):
    with database() as db:
        db.execute(f"INSERT OR REPLACE INTO {table} (id, data) VALUES (?, ?)",
                   (record["id"], json.dumps(record, separators=(",", ":"))))
        db.commit()


def usage():
    total = 0
    for path in ROOT.rglob("*"):
        try:
            if path.is_file() and not path.name.endswith(("-shm", "-wal")):
                total += path.stat().st_size
        except FileNotFoundError:
            continue
    return total


def space_check(add=0):
    if usage() + add > LIMIT or shutil.disk_usage(ROOT).free < add + 128 * 1024**2:
        raise ValueError("Local storage limit reached. Remove unused jobs or free disk space.")


class Cancelled(Exception):
    pass


class JobContext:
    def __init__(self, job):
        self.job = job
        self.cancelled = threading.Event()
        self.lock = threading.Lock()
        self.children = set()

    def check(self):
        if self.cancelled.is_set():
            raise Cancelled

    def register(self, child):
        with self.lock:
            self.check()
            self.children.add(child)

    def unregister(self, child):
        with self.lock:
            self.children.discard(child)

    def cancel(self):
        with self.lock:
            self.cancelled.set()
            for child in self.children:
                if child.poll() is None:
                    try:
                        child.kill()
                    except ProcessLookupError:
                        pass

    def update(self, progress, detail):
        self.check()
        space_check()
        self.job.update(progress=round(float(progress), 3), detail=detail)
        put("jobs", self.job)


@asynccontextmanager
async def lifespan(app):
    ROOT.mkdir(parents=True, exist_ok=True)
    with database() as db:
        db.execute("PRAGMA journal_mode=WAL")
        for table in ("media", "templates", "jobs"):
            db.execute(f"CREATE TABLE IF NOT EXISTS {table} (id TEXT PRIMARY KEY, data TEXT NOT NULL)")
        for row in db.execute("SELECT data FROM jobs"):
            job = json.loads(row["data"])
            if job["status"] in {"running", "queued"}:
                shutil.rmtree(ROOT / "jobs" / job["id"], ignore_errors=True)
                job.update(status="interrupted", detail="CleanFrame closed during this job. Start a new job to retry.")
                db.execute("UPDATE jobs SET data = ? WHERE id = ?", (json.dumps(job), job["id"]))
        db.commit()
    app.state.pool = ThreadPoolExecutor(max_workers=WORKERS, thread_name_prefix="cleanframe")
    try:
        yield
    finally:
        with ACTIVE_LOCK:
            contexts = list(ACTIVE.values())
        for context in contexts:
            context.cancel()
        app.state.pool.shutdown(wait=True)


app = FastAPI(title="CleanFrame", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)


@app.middleware("http")
async def local_only(request, call_next):
    if request.url.hostname not in {"localhost", "127.0.0.1", "::1", "[::1]", "testserver"}:
        return JSONResponse({"detail": "Open CleanFrame on localhost."}, status_code=403)
    if request.method in {"POST", "PUT", "PATCH", "DELETE"}:
        origin = request.headers.get("origin")
        if ((origin and urlsplit(origin).netloc != request.headers.get("host"))
                or request.headers.get("x-cleanframe") != "local"):
            return JSONResponse({"detail": "Use the local CleanFrame interface."}, status_code=403)
    return await call_next(request)


def save_upload(upload, path, limit):
    size = 0
    with FILE_LOCK, path.open("xb") as output:
        while data := upload.file.read(1024 * 1024):
            size += len(data)
            if size > limit:
                raise ValueError(f"File exceeds the {limit // 1024**2} MiB upload limit.")
            space_check(len(data))
            output.write(data)
    if size == 0:
        raise ValueError("The file is empty.")
    return size


def playback_proxy(source, target, meta):
    audio = ["-map", "0:a:0", "-c:a", "aac", "-b:a", "128k"] if meta["audio"] else ["-an"]
    command = ffmpeg("-protocol_whitelist", "file", "-i", source, "-map", "0:v:0", "-c:v", "copy", *audio, "-movflags", "+faststart", target)
    subprocess.run(command, capture_output=True, check=True, timeout=240)


@app.post("/api/videos", status_code=201)
def upload_video(file: UploadFile = File(), authorized: bool = Form(False)):
    if not authorized:
        raise HTTPException(422, "Confirm you own or have permission to edit this video.")
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in {".mp4", ".mov"}:
        raise HTTPException(422, "Choose an MP4 or MOV file.")
    identifier = uuid4().hex
    folder = ROOT / "media" / identifier
    folder.mkdir(parents=True)
    source = folder / ("source" + suffix)
    try:
        size = save_upload(file, source, MAX_UPLOAD)
        info = inspect(source)
        space_check(size)
        playback_proxy(source, folder / "playback.mp4", info)
        record = {"id": identifier, "name": Path(file.filename or source.name).name,
                  "suffix": suffix, "bytes": size, **info}
        put("media", record)
    except subprocess.CalledProcessError as error:
        shutil.rmtree(folder, ignore_errors=True)
        LOGGER.warning("Media probe or playback copy failed: %s", error.stderr)
        raise HTTPException(422, "The file could not be decoded for local playback.") from None
    except (ValueError, OSError, subprocess.TimeoutExpired) as error:
        shutil.rmtree(folder, ignore_errors=True)
        raise HTTPException(422, str(error)) from None
    finally:
        file.file.close()
    return record


@app.get("/api/videos/{identifier}/metadata")
def metadata(identifier: UUID):
    return get("media", identifier.hex)


@app.get("/api/videos/{identifier}/playback")
def playback(identifier: UUID):
    get("media", identifier.hex)
    return FileResponse(ROOT / "media" / identifier.hex / "playback.mp4", media_type="video/mp4")


@app.delete("/api/videos/{identifier}")
def remove_source(identifier: UUID):
    with ACTIVE_LOCK, database() as db:
        get("media", identifier.hex)
        rows = db.execute("SELECT data FROM jobs").fetchall()
        related = [job["id"] for job in (json.loads(row["data"]) for row in rows) if job["media_id"] == identifier.hex]
        if any(job_id in ACTIVE for job_id in related):
            raise HTTPException(409, "Cancel this source's jobs and wait for them to stop first.")
        for job_id in related:
            folder = ROOT / "jobs" / job_id
            if folder.exists():
                shutil.rmtree(folder)
        shutil.rmtree(ROOT / "media" / identifier.hex)
        db.executemany("DELETE FROM jobs WHERE id = ?", ((job_id,) for job_id in related))
        db.execute("DELETE FROM media WHERE id = ?", (identifier.hex,))
        db.commit()
    return {"deleted": True}


@app.post("/api/templates", status_code=201)
def upload_template(file: UploadFile = File()):
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in {".png", ".exr"}:
        raise HTTPException(422, "Choose an RGBA PNG or EXR file.")
    identifier = uuid4().hex
    folder = ROOT / "templates" / identifier
    folder.mkdir(parents=True)
    path = folder / ("template" + suffix)
    try:
        save_upload(file, path, 32 * 1024**2)
        template = load_template(path)
        record = {"id": identifier, "name": Path(file.filename or path.name).name,
                  "suffix": suffix, "width": template.shape[1], "height": template.shape[0]}
        put("templates", record)
    except (ValueError, OSError, RuntimeError) as error:
        shutil.rmtree(folder, ignore_errors=True)
        raise HTTPException(422, str(error)) from None
    finally:
        file.file.close()
    return record


class Stroke(BaseModel):
    radius: int = Field(ge=1, le=120)
    points: list[tuple[int, int]] = Field(min_length=1, max_length=2000)


class Span(BaseModel):
    start: int = Field(ge=0)
    end: int = Field(gt=0)
    box: tuple[int, int, int, int] | None
    confidence: Literal["proposed", "review", "missing", "manual", "skip"] = "manual"
    strokes: list[Stroke] = Field(default_factory=list, max_length=80)


class AnalysisInput(BaseModel):
    media_id: UUID


class DetectionInput(AnalysisInput):
    fade_seconds: float | None = Field(default=None, ge=0, le=1)


class Settings(AnalysisInput):
    mode: Literal["inpaint", "reconstruct", "flat", "inverse", "lettering"] = "inpaint"
    padding: int = Field(default=0, ge=0, le=64)
    lettering_polarity: Literal["auto", "dark", "light"] = "auto"
    template_id: UUID | None = None
    track: list[Span] = Field(min_length=1, max_length=110000)
    preset: Literal["balanced", "maximum", "lossless", "archive"] = "lossless"
    audio: Literal["copy", "convert"] = "copy"
    space: Literal["encoded", "linear"] = "encoded"


class PreviewInput(Settings):
    start: int = Field(default=0, ge=0)
    seconds: Literal[3, 4, 5] = 4


class ExportInput(Settings):
    approved_preview: UUID


def validate_settings(settings, media, full=False):
    if settings.mode == "reconstruct" and not can_reconstruct():
        raise HTTPException(422, "Install the local reconstruction model to use this method.")
    if settings.mode == "inverse" and settings.template_id is None:
        raise HTTPException(422, "Choose an RGBA template for inverse blending.")
    if settings.mode == "inverse":
        get("templates", settings.template_id.hex)
    cursor = 0
    area = media["width"] * media["height"]
    for span in settings.track:
        if span.start != cursor or not span.start < span.end <= media["frames"]:
            raise HTTPException(422, "The track must contain consecutive, non-overlapping frame ranges.")
        cursor = span.end
        if span.box is not None:
            x, y, w, h = span.box
            if not (0 <= x < x+w <= media["width"] and 0 <= y < y+h <= media["height"] and w*h <= area * 0.15):
                raise HTTPException(422, "Each watermark region must fit inside the frame and cover at most 15% of it.")
            if any(not 0 <= px < w or not 0 <= py < h for stroke in span.strokes for px, py in stroke.points):
                raise HTTPException(422, "Brush points must be inside their region.")
        elif full and span.confidence != "skip":
            raise HTTPException(422, "Mark or explicitly skip every missing interval before exporting.")
    if cursor != media["frames"]:
        raise HTTPException(422, "The track must cover the clip.")
    if not any(span.box for span in settings.track):
        raise HTTPException(422, "Mark at least one watermark region.")


def serialized(settings):
    data = settings.model_dump(mode="json", include=set(Settings.model_fields))
    data["media_id"] = settings.media_id.hex
    data["template_id"] = settings.template_id.hex if settings.template_id else None
    data["restoration_version"] = RESTORATION_VERSION[settings.mode]
    return data


def run_job(context):
    job = context.job
    folder = ROOT / "jobs" / job["id"]
    try:
        context.check()
        folder.mkdir(parents=True)
        job.update(status="running")
        context.update(0, "Starting")
        media = get("media", job["media_id"])
        source = ROOT / "media" / media["id"] / ("source" + media["suffix"])
        if job["kind"] == "analysis":
            job["result"] = detect(source, media, context, fade_seconds=job.get("fade_seconds"))
        else:
            settings = job["settings"]
            preview = job["kind"] == "preview"
            extension = ".mkv" if not preview and settings["preset"] == "archive" else ".mp4"
            temporary = folder / ("rendering" + extension)
            template = None
            if settings["mode"] == "inverse":
                item = get("templates", settings["template_id"])
                template = load_template(ROOT / "templates" / item["id"] / ("template" + item["suffix"]))
            start = job.get("start_frame", 0)
            count = job.get("frame_count", media["frames"])
            job["report"] = render(source, temporary, media, settings, context, template, start, count, preview)
            context.check()
            temporary.rename(folder / ("cleanframe" + extension))
            job["extension"] = extension
        with context.lock:
            context.check()
            job.update(status="complete", progress=1, detail="Ready to review" if job["kind"] == "analysis" else "Verified")
            put("jobs", job)
    except Cancelled:
        shutil.rmtree(folder, ignore_errors=True)
        job.update(status="cancelled", detail="Cancelled. Partial output removed.")
        put("jobs", job)
    except Exception as error:
        shutil.rmtree(folder, ignore_errors=True)
        if context.cancelled.is_set():
            job.update(status="cancelled", detail="Cancelled. Partial output removed.")
        else:
            LOGGER.exception("Job failed")
            job.update(status="failed", detail=str(error) if isinstance(error, (ValueError, OSError))
                       else "Processing failed. See the local console for details.")
        put("jobs", job)
    finally:
        with ACTIVE_LOCK:
            ACTIVE.pop(job["id"], None)


def queue_job(kind, media_id, **options):
    with ACTIVE_LOCK:
        get("media", media_id)
        if len(ACTIVE) >= 8:
            raise HTTPException(409, "The local queue is full. Wait for a job to finish or cancel one.")
        job = {"id": uuid4().hex, "kind": kind, "media_id": media_id, "status": "queued", "progress": 0,
               "detail": "Waiting for local worker", **options}
        context = JobContext(job)
        put("jobs", job)
        ACTIVE[job["id"]] = context
        app.state.pool.submit(run_job, context)
        return public_job(job.copy())


def public_job(job):
    return {key: value for key, value in job.items() if key != "settings"}


def can_reconstruct():
    return MODEL_PATH.is_file() and find_spec("onnxruntime") is not None


@app.get("/api/capabilities")
def capabilities():
    return {"reconstruction": can_reconstruct()}


@app.post("/api/jobs/analysis", status_code=202)
def analyze(settings: DetectionInput):
    return queue_job("analysis", settings.media_id.hex, fade_seconds=settings.fade_seconds)


@app.post("/api/jobs/preview", status_code=202)
def preview(settings: PreviewInput):
    media = get("media", settings.media_id.hex)
    validate_settings(settings, media)
    if settings.start >= media["frames"]:
        raise HTTPException(422, "Move the preview inside the clip.")
    count = min(media["frames"] - settings.start, round(float(Fraction(media["fps"])) * settings.seconds))
    return queue_job("preview", media["id"], settings=serialized(settings), start_frame=settings.start, frame_count=count)


@app.post("/api/jobs", status_code=202)
def full_export(settings: ExportInput):
    media = get("media", settings.media_id.hex)
    validate_settings(settings, media, full=True)
    approved = get("jobs", settings.approved_preview.hex)
    data = serialized(settings)
    previous = {"padding": 0, "restoration_version": 1, "lettering_polarity": "dark", **approved.get("settings", {})}
    if approved["kind"] != "preview" or approved["status"] != "complete" or previous != data:
        raise HTTPException(409, "Generate and approve a new preview for these settings.")
    return queue_job("export", media["id"], settings=data)


@app.get("/api/jobs/{identifier}")
def status(identifier: UUID):
    return public_job(get("jobs", identifier.hex))


@app.get("/api/jobs/{identifier}/review")
def review_preview(identifier: UUID):
    job = get("jobs", identifier.hex)
    if job["kind"] != "preview" or job["status"] != "complete":
        raise HTTPException(409, "This preview is unavailable for review.")
    return {"preview": public_job(job), "media": get("media", job["media_id"]), "settings": job["settings"]}


@app.get("/api/jobs")
def jobs():
    with database() as db:
        return [public_job(json.loads(row["data"])) for row in db.execute("SELECT data FROM jobs ORDER BY rowid DESC")]


@app.post("/api/jobs/{identifier}/cancel")
def cancel(identifier: UUID):
    job = get("jobs", identifier.hex)
    with ACTIVE_LOCK:
        context = ACTIVE.get(job["id"])
        if context:
            context.cancel()
    return {"status": "cancelling" if context else job["status"]}


@app.get("/api/jobs/{identifier}/output")
def output(identifier: UUID, download: bool = False):
    job = get("jobs", identifier.hex)
    if job["status"] != "complete" or "extension" not in job:
        raise HTTPException(409, "Output is still unavailable.")
    filename = "cleanframe" + job["extension"]
    return FileResponse(ROOT / "jobs" / job["id"] / filename,
                        media_type="video/mp4" if job["extension"] == ".mp4" else "video/x-matroska",
                        filename=filename if download else None)


@app.get("/api/jobs/{identifier}/report")
def report(identifier: UUID):
    job = get("jobs", identifier.hex)
    if job["status"] != "complete" or "report" not in job:
        raise HTTPException(409, "The verification report is unavailable.")
    return JSONResponse(job["report"], headers={"Content-Disposition": 'attachment; filename="cleanframe-report.json"'})


@app.delete("/api/jobs/{identifier}")
def cleanup(identifier: UUID):
    job = get("jobs", identifier.hex)
    with ACTIVE_LOCK:
        if job["id"] in ACTIVE:
            raise HTTPException(409, "Cancel the job and wait for it to stop before deleting it.")
        shutil.rmtree(ROOT / "jobs" / job["id"], ignore_errors=True)
        with database() as db:
            db.execute("DELETE FROM jobs WHERE id = ?", (job["id"],))
            db.commit()
    return {"deleted": True}


if WEB.exists():
    app.mount("/", StaticFiles(directory=WEB, html=True), name="web")
