"""Local prompt API backed by a ComfyUI SDXL workflow."""

import json
import logging
import math
import re
import secrets
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

from flask import Flask, jsonify, request

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "image-repository"
COMFY_URL = "http://127.0.0.1:8188"
TIMEOUT_SECONDS = 900
app = Flask(__name__, static_folder="static", static_url_path="/static")
app.config["MAX_CONTENT_LENGTH"] = 64 * 1024
logger = logging.getLogger(__name__)


def validate(data):
    if not isinstance(data, dict):
        raise ValueError("Request body must be a JSON object.")
    allowed = {"prompt", "negative_prompt", "filename", "width", "height", "steps", "cfg", "seed"}
    unknown = set(data) - allowed
    if unknown:
        raise ValueError(f"Unknown fields: {', '.join(sorted(unknown))}")
    prompt = data.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 4000:
        raise ValueError("prompt must be a non-empty string of at most 4000 characters.")
    negative = data.get("negative_prompt", "")
    if not isinstance(negative, str) or len(negative) > 4000:
        raise ValueError("negative_prompt must be a string of at most 4000 characters.")
    filename = data.get("filename", f"sdxl-{uuid.uuid4().hex}.png")
    if not isinstance(filename, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,119}\.png", filename):
        raise ValueError("filename must be a simple .png name containing letters, digits, underscores or hyphens.")
    values = {}
    for key, default, low, high in (("width", 1024, 512, 1536), ("height", 1024, 512, 1536),
                                    ("steps", 30, 1, 100), ("seed", secrets.randbits(32), 0, 2**64 - 1)):
        value = data.get(key, default)
        if type(value) is not int or not low <= value <= high:
            raise ValueError(f"{key} must be an integer between {low} and {high}.")
        if key in {"width", "height"} and value % 64:
            raise ValueError(f"{key} must be a multiple of 64.")
        values[key] = value
    if values["width"] * values["height"] > 1536 * 1024:
        raise ValueError("Image area must not exceed 1536 x 1024 pixels.")
    cfg = data.get("cfg", 7.0)
    if type(cfg) not in (int, float) or not math.isfinite(cfg) or not 1 <= cfg <= 20:
        raise ValueError("cfg must be a finite number between 1 and 20.")
    return {"prompt": prompt.strip(), "negative_prompt": negative, "filename": filename, "cfg": cfg, **values}


def workflow(params):
    return {
        "1": {"class_type": "DiffusersLoader", "inputs": {"model_path": "sdxl"}},
        "2": {"class_type": "CLIPTextEncode", "inputs": {"text": params["prompt"], "clip": ["1", 1]}},
        "3": {"class_type": "CLIPTextEncode", "inputs": {"text": params["negative_prompt"], "clip": ["1", 1]}},
        "4": {"class_type": "EmptyLatentImage", "inputs": {
            "width": params["width"], "height": params["height"], "batch_size": 1}},
        "5": {"class_type": "KSampler", "inputs": {
            "model": ["1", 0], "positive": ["2", 0], "negative": ["3", 0],
            "latent_image": ["4", 0], "seed": params["seed"], "steps": params["steps"],
            "cfg": params["cfg"], "sampler_name": "dpmpp_2m", "scheduler": "karras", "denoise": 1.0}},
        "6": {"class_type": "VAEDecode", "inputs": {"samples": ["5", 0], "vae": ["1", 2]}},
        "7": {"class_type": "PreviewImage", "inputs": {"images": ["6", 0]}},
    }


def comfy_request(path, body=None):
    payload = None if body is None else json.dumps(body).encode("utf-8")
    req = urllib.request.Request(COMFY_URL + path, data=payload, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as response:
        return response.read()


def generate(params):
    submission = json.loads(comfy_request("/prompt", {"prompt": workflow(params), "client_id": uuid.uuid4().hex}))
    prompt_id = submission["prompt_id"]
    deadline = time.monotonic() + TIMEOUT_SECONDS
    while time.monotonic() < deadline:
        history = json.loads(comfy_request("/history/" + urllib.parse.quote(prompt_id, safe="")))
        if prompt_id in history:
            entry = history[prompt_id]
            status = entry.get("status", {})
            if status.get("status_str") == "error":
                messages = status.get("messages", [])
                logger.error("ComfyUI job %s failed: %s", prompt_id, messages)
                details = next((message[1].get("exception_message", "Unknown error")
                                for message in reversed(messages)
                                if message[0] == "execution_error"), "Unknown error")
                raise RuntimeError(f"ComfyUI execution failed: {details}")
            images = entry.get("outputs", {}).get("7", {}).get("images", [])
            if not status.get("completed") or len(images) != 1:
                raise RuntimeError("ComfyUI completed without exactly one preview image.")
            image = images[0]
            query = urllib.parse.urlencode({key: image[key] for key in ("filename", "subfolder", "type")})
            data = comfy_request("/view?" + query)
            if not data.startswith(b"\x89PNG\r\n\x1a\n"):
                raise RuntimeError("ComfyUI returned an invalid PNG.")
            return data, prompt_id
        time.sleep(1)
    raise TimeoutError(f"ComfyUI generation timed out; job {prompt_id} may still be running.")


@app.get("/")
def index():
    return app.send_static_file("index.html")


@app.post("/api/generate")
def api_generate():
    try:
        params = validate(request.get_json(silent=True))
    except ValueError as exc:
        return jsonify(error=str(exc)), 400
    target = OUTPUT / params["filename"]
    prompt_target = target.with_suffix(".txt")
    image_created = prompt_created = False
    try:
        OUTPUT.mkdir(parents=True, exist_ok=True)
        # Reserve both names before queuing work, including across simultaneous requests.
        with target.open("xb") as output:
            image_created = True
            with prompt_target.open("x", encoding="utf-8", newline="\n") as prompt_file:
                prompt_created = True
                image, prompt_id = generate(params)
                prompt_file.write(f"Prompt:\n{params['prompt']}\n\nNegative prompt:\n{params['negative_prompt']}\n")
                output.write(image)
    except Exception as exc:
        for path, created in ((target, image_created), (prompt_target, prompt_created)):
            if created:
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    logger.exception("Could not remove incomplete file %s", path)
        if isinstance(exc, FileExistsError) and not prompt_created:
            return jsonify(error="An image or prompt file with that name already exists."), 409
        if not isinstance(exc, (urllib.error.URLError, TimeoutError, RuntimeError, OSError, KeyError, ValueError)):
            raise
        logger.exception("Image generation failed")
        return jsonify(error=str(exc)), 502
    return jsonify(filename=params["filename"], path=str(target), prompt_path=str(prompt_target), seed=params["seed"],
                   prompt_id=prompt_id, image_url="/api/images/" + params["filename"]), 201


@app.get("/api/images/<filename>")
def image_file(filename):
    from flask import send_from_directory
    return send_from_directory(OUTPUT, filename)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5005, threaded=True)
