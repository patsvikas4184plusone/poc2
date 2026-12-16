"""Local image-caption collection and SDXL LoRA training application."""

import fcntl
import json
import os
import re
import shutil
import subprocess
import sys
import uuid
from io import BytesIO
from pathlib import Path
from urllib.parse import urlparse

from flask import Flask, jsonify, request, send_file
from PIL import Image, ImageOps, UnidentifiedImageError

ROOT = Path(__file__).resolve().parent
TRAIN = ROOT.parent / "train-sdxl-model"
DATASET = TRAIN / "datasets" / "images"
RUNS = TRAIN / "runs"
app = Flask(__name__, static_folder="static", static_url_path="/static")
app.config.update(MAX_CONTENT_LENGTH=16 * 1024 * 1024, TRUSTED_HOSTS=["localhost", "127.0.0.1"])
ID = re.compile(r"^[0-9a-f]{32}$")


@app.before_request
def protect_local_actions():
    if request.method in {"POST", "DELETE"}:
        origin = request.headers.get("Origin")
        if request.headers.get("X-Requested-With") != "sdxl-training":
            return jsonify(error="Missing application request header."), 403
        if origin and urlparse(origin).netloc != request.host:
            return jsonify(error="Cross-origin requests are not allowed."), 403


@app.errorhandler(413)
def too_large(_error):
    return jsonify(error="Upload is larger than 16 MB."), 413


@app.get("/")
def index():
    return app.send_static_file("index.html")


@app.get("/api/images")
def images():
    DATASET.mkdir(parents=True, exist_ok=True)
    samples = []
    for folder in sorted(DATASET.iterdir()):
        if folder.is_dir() and ID.fullmatch(folder.name) and (folder / "image.png").is_file() and (folder / "caption.txt").is_file():
            samples.append({"id": folder.name, "caption": (folder / "caption.txt").read_text(encoding="utf-8")})
    return jsonify(samples)


@app.get("/api/images/<sample_id>")
def image(sample_id):
    if not ID.fullmatch(sample_id):
        return jsonify(error="Invalid image ID."), 400
    path = DATASET / sample_id / "image.png"
    if not path.is_file():
        return jsonify(error="Image not found."), 404
    return send_file(path, mimetype="image/png")


@app.post("/api/images")
def add_image():
    caption = request.form.get("caption", "").strip()
    upload = request.files.get("image")
    if not caption or len(caption) > 4000:
        return jsonify(error="Description is required and must be at most 4000 characters."), 400
    if upload is None:
        return jsonify(error="An image is required."), 400
    try:
        with Image.open(BytesIO(upload.read())) as source:
            if source.format not in {"PNG", "JPEG", "WEBP"}:
                raise ValueError("Use a PNG, JPEG, or WebP image.")
            if source.width * source.height > 40_000_000:
                raise ValueError("Image must be no larger than 40 megapixels.")
            image_data = ImageOps.exif_transpose(source).convert("RGB")
            image_data.load()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        return jsonify(error=f"Invalid image: {exc}"), 400
    except ValueError as exc:
        return jsonify(error=str(exc)), 400
    DATASET.mkdir(parents=True, exist_ok=True)
    sample_id = uuid.uuid4().hex
    folder = DATASET / sample_id
    folder.mkdir()
    try:
        image_data.save(folder / "image.png", format="PNG")
        (folder / "caption.txt").write_text(caption, encoding="utf-8")
    except OSError:
        shutil.rmtree(folder)
        app.logger.exception("Could not save training image")
        return jsonify(error="Could not save image and description."), 500
    return jsonify(id=sample_id, caption=caption), 201


@app.delete("/api/images/<sample_id>")
def delete_image(sample_id):
    if not ID.fullmatch(sample_id):
        return jsonify(error="Invalid image ID."), 400
    folder = DATASET / sample_id
    if not folder.is_dir() or folder.is_symlink():
        return jsonify(error="Image not found."), 404
    try:
        shutil.rmtree(folder)
    except OSError:
        app.logger.exception("Could not remove training image")
        return jsonify(error="Could not remove training image."), 500
    return jsonify(deleted=sample_id)


def job_status(job):
    path = job / "status.json"
    if not path.is_file():
        return {"state": "interrupted", "error": "Job status is missing."}
    status = json.loads(path.read_text(encoding="utf-8"))
    if status["state"] == "running":
        with (RUNS / ".training.lock").open("a+") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                lock.seek(0)
                if lock.read().strip() != job.name:
                    status["state"] = "interrupted"
            else:
                status["state"] = "interrupted"
    return status


@app.get("/api/jobs")
def jobs():
    RUNS.mkdir(parents=True, exist_ok=True)
    return jsonify([
        {"id": p.name, **job_status(p)}
        for p in sorted(RUNS.iterdir(), key=lambda entry: entry.stat().st_mtime, reverse=True)
        if p.is_dir() and ID.fullmatch(p.name)
    ])


@app.get("/api/jobs/<job_id>/log")
def job_log(job_id):
    if not ID.fullmatch(job_id):
        return jsonify(error="Invalid job ID."), 400
    job = RUNS / job_id
    if not job.is_dir():
        return jsonify(error="Job not found."), 404
    log = job / "training.log"
    if not log.exists():
        return jsonify(log="")
    with log.open("rb") as stream:
        stream.seek(0, os.SEEK_END)
        stream.seek(max(0, stream.tell() - 16000))
        return jsonify(log=stream.read().decode("utf-8", errors="replace"))


@app.post("/api/jobs")
def start_job():
    data = request.get_json(silent=True)
    if not isinstance(data, dict) or set(data) != {"steps"} or type(data["steps"]) is not int or not 1 <= data["steps"] <= 10000:
        return jsonify(error="steps must be an integer between 1 and 10000."), 400
    if not (TRAIN / "trainer" / "train_text_to_image_lora_sdxl.py").is_file() or not (TRAIN / "model" / "tokenizer" / "tokenizer_config.json").is_file():
        return jsonify(error="Training model or trainer is missing. Run setup_model.py first."), 400
    DATASET.mkdir(parents=True, exist_ok=True)
    samples = [p for p in sorted(DATASET.iterdir()) if p.is_dir() and ID.fullmatch(p.name) and (p / "image.png").is_file() and (p / "caption.txt").is_file()]
    if not samples:
        return jsonify(error="Add at least one image and description before training."), 400
    RUNS.mkdir(parents=True, exist_ok=True)
    lock = (RUNS / ".training.lock").open("a+")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()
        return jsonify(error="A training job is already running."), 409
    job_id = uuid.uuid4().hex
    job = RUNS / job_id
    try:
        lock.seek(0)
        lock.truncate()
        lock.write(job_id)
        lock.flush()
        snapshot = job / "dataset"
        snapshot.mkdir(parents=True)
        with (snapshot / "metadata.jsonl").open("w", encoding="utf-8") as metadata:
            for sample in samples:
                name = sample.name + ".png"
                shutil.copyfile(sample / "image.png", snapshot / name)
                metadata.write(json.dumps({"file_name": name, "text": (sample / "caption.txt").read_text(encoding="utf-8")}) + "\n")
        (job / "status.json").write_text(json.dumps({"state": "running", "steps": data["steps"]}), encoding="utf-8")
        with (job / "training.log").open("a", encoding="utf-8") as log:
            subprocess.Popen(
                [sys.executable, str(TRAIN / "run_job.py"), str(job), str(data["steps"]), str(lock.fileno())],
                cwd=TRAIN, pass_fds=(lock.fileno(),), stdin=subprocess.DEVNULL,
                stdout=log, stderr=subprocess.STDOUT,
            )
    except OSError:
        app.logger.exception("Could not start training job")
        if job.exists():
            (job / "status.json").write_text(json.dumps({"state": "failed", "error": "Could not start job; see application log."}), encoding="utf-8")
        return jsonify(error="Could not start training job; see application log."), 500
    finally:
        lock.close()
    return jsonify(id=job_id, state="running"), 202


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5007, debug=False, threaded=True)
