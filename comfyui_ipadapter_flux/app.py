"""Local prompt API backed by a ComfyUI FLUX.1-dev workflow."""

import json
import logging
import math
import mimetypes
import re
import secrets
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from io import BytesIO
from pathlib import Path

from flask import Flask, jsonify, request
from PIL import Image, ImageOps, UnidentifiedImageError

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT.parent / "image-repository"
COMFY_URL = "http://127.0.0.1:8189"
TIMEOUT_SECONDS = 900
app = Flask(__name__, root_path=str(ROOT), static_folder="static", static_url_path="/static")
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024
logger = logging.getLogger(__name__)


def validate(data, reference_image=None):
    if not isinstance(data, dict):
        raise ValueError("Request body must be a JSON object or multipart form.")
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
    filename = data.get("filename", f"flux-{uuid.uuid4().hex}.png")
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
    cfg = data.get("cfg", 3.5)
    if type(cfg) not in (int, float) or not math.isfinite(cfg) or not 1 <= cfg <= 20:
        raise ValueError("cfg must be a finite number between 1 and 20.")
    params = {"prompt": prompt.strip(), "negative_prompt": negative, "filename": filename, "cfg": cfg, **values}
    if reference_image is not None:
        image_bytes, image_extension = validate_reference_image(reference_image)
        params["reference_image_bytes"] = image_bytes
        original_name = (reference_image.filename or "reference").replace("\\", "/")
        params["reference_image_name"] = re.sub(r"[\x00-\x1f\x7f]", "", Path(original_name).name)
        params["reference_image_ext"] = image_extension
    return params


def validate_reference_image(reference_image):
    image_bytes = reference_image.read()
    try:
        with Image.open(BytesIO(image_bytes)) as image:
            if image.format not in {"PNG", "JPEG", "WEBP"}:
                raise ValueError("reference_image must be a PNG, JPEG, or WebP image.")
            if image.width * image.height > 40_000_000:
                raise ValueError("reference_image must be no larger than 40 megapixels.")
            extension = image.format.lower()
            image.verify()
    except (Image.DecompressionBombError, UnidentifiedImageError, OSError) as exc:
        raise ValueError("reference_image must be a valid PNG, JPEG, or WebP image.") from exc
    return image_bytes, extension


def caption_workflow(filename):
    return {
        "1": {"class_type": "LoadImage", "inputs": {"image": filename}},
        "2": {"class_type": "DownloadAndLoadFlorence2Model", "inputs": {
            "model": "microsoft/Florence-2-base", "precision": "fp16", "attention": "sdpa"}},
        "3": {"class_type": "Florence2Run", "inputs": {
            "image": ["1", 0], "florence2_model": ["2", 0],
            "text_input": "", "task": "more_detailed_caption", "fill_mask": False,
            "keep_model_loaded": False, "max_new_tokens": 512, "num_beams": 3,
            "do_sample": False}},
        "4": {"class_type": "PromptTextOutput", "inputs": {"text": ["3", 2]}},
    }


def workflow(params):
    graph = {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "flux1-dev-fp8.safetensors"}},
        "2": {"class_type": "CLIPTextEncode", "inputs": {"text": params["prompt"], "clip": ["1", 1]}},
        "3": {"class_type": "CLIPTextEncode", "inputs": {"text": params["negative_prompt"], "clip": ["1", 1]}},
        "4": {"class_type": "EmptySD3LatentImage", "inputs": {
            "width": params["width"], "height": params["height"], "batch_size": 1}},
        "5": {"class_type": "KSampler", "inputs": {
            "model": ["1", 0], "positive": ["11", 0], "negative": ["3", 0],
            "latent_image": ["4", 0], "seed": params["seed"], "steps": params["steps"],
            "cfg": params["cfg"], "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0}},
        "6": {"class_type": "VAEDecode", "inputs": {"samples": ["5", 0], "vae": ["1", 2]}},
        "7": {"class_type": "PreviewImage", "inputs": {"images": ["6", 0]}},
        "11": {"class_type": "FluxGuidance", "inputs": {"conditioning": ["2", 0], "guidance": 3.5}},
    }
    if params.get("reference_image"):
        graph["8"] = {"class_type": "LoadImage", "inputs": {"image": params["reference_image"]}}
        graph["9"] = {"class_type": "IPAdapterFluxLoader", "inputs": {
            "ipadapter": "ip-adapter.bin", "clip_vision": "google/siglip-so400m-patch14-384",
            "provider": "cuda"}}
        graph["10"] = {"class_type": "ApplyIPAdapterFlux", "inputs": {
            "model": ["1", 0], "ipadapter_flux": ["9", 0], "image": ["8", 0],
            "weight": 0.8, "start_percent": 0.0, "end_percent": 1.0}}
        graph["5"]["inputs"]["model"] = ["10", 0]
    return graph


def comfy_request(path, body=None):
    payload = None if body is None else json.dumps(body).encode("utf-8")
    req = urllib.request.Request(COMFY_URL + path, data=payload, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as response:
        return response.read()


def upload_reference_image(image_bytes, extension):
    filename = f"ipadapter-{uuid.uuid4().hex}.{extension}"
    boundary = f"----copilot{uuid.uuid4().hex}"
    mime_type = mimetypes.types_map.get(f".{extension}", "application/octet-stream")
    body = (
        f"--{boundary}\r\n"
        'Content-Disposition: form-data; name="image"; filename="' + filename + '"\r\n'
        f"Content-Type: {mime_type}\r\n\r\n"
    ).encode("ascii") + image_bytes + f"\r\n--{boundary}--\r\n".encode("ascii")
    req = urllib.request.Request(
        COMFY_URL + "/upload/image",
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    with urllib.request.urlopen(req, timeout=30) as response:
        uploaded = json.loads(response.read())
    filename = uploaded["name"]
    if not isinstance(filename, str) or Path(filename).name != filename or filename in {".", ".."}:
        raise RuntimeError("ComfyUI returned an invalid reference image filename.")
    return filename


def wait_for_comfy(prompt_id):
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
            if not status.get("completed"):
                raise RuntimeError("ComfyUI returned an incomplete job.")
            return entry
        time.sleep(1)
    raise TimeoutError(f"ComfyUI job {prompt_id} timed out and may still be running.")


def remove_reference_image(filename):
    input_path = ROOT / "ComfyUI" / "input" / filename
    try:
        input_path.unlink(missing_ok=True)
    except OSError:
        logger.exception("Could not remove temporary reference image %s", input_path)


def caption_image(image_bytes, extension):
    filename = upload_reference_image(image_bytes, extension)
    cleanup = True
    try:
        try:
            submission = json.loads(comfy_request("/prompt", {
                "prompt": caption_workflow(filename), "client_id": uuid.uuid4().hex}))
        except (urllib.error.URLError, OSError, ValueError):
            # Submission may have succeeded even if the response was lost.
            cleanup = False
            raise
        try:
            entry = wait_for_comfy(submission["prompt_id"])
        except (TimeoutError, urllib.error.URLError, OSError):
            # The queued job can still need its input after a timeout or disconnect.
            cleanup = False
            raise
        texts = entry.get("outputs", {}).get("4", {}).get("text", [])
        if not isinstance(texts, list) or len(texts) != 1 or not isinstance(texts[0], str) or not texts[0].strip():
            raise RuntimeError("Florence-2 returned an empty or invalid caption.")
        prompt = texts[0].strip()
        if len(prompt) > 4000:
            raise RuntimeError("Florence-2 returned a caption longer than 4000 characters.")
        return prompt
    finally:
        if cleanup:
            remove_reference_image(filename)
        else:
            logger.warning("Retaining ComfyUI input %s because the caption job may still be running", filename)


def generate(params):
    reference_filename = None
    cleanup = True
    try:
        if "reference_image_bytes" in params:
            reference_filename = upload_reference_image(params["reference_image_bytes"], params["reference_image_ext"])
            params = {**params, "reference_image": reference_filename}
        try:
            submission = json.loads(comfy_request("/prompt", {"prompt": workflow(params), "client_id": uuid.uuid4().hex}))
        except (urllib.error.URLError, OSError, ValueError):
            cleanup = False
            raise
        prompt_id = submission["prompt_id"]
        try:
            entry = wait_for_comfy(prompt_id)
        except (TimeoutError, urllib.error.URLError, OSError):
            cleanup = False
            raise
        images = entry.get("outputs", {}).get("7", {}).get("images", [])
        if len(images) != 1:
            raise RuntimeError("ComfyUI completed without exactly one preview image.")
        image = images[0]
        query = urllib.parse.urlencode({key: image[key] for key in ("filename", "subfolder", "type")})
        data = comfy_request("/view?" + query)
        if not data.startswith(b"\x89PNG\r\n\x1a\n"):
            raise RuntimeError("ComfyUI returned an invalid PNG.")
        return data, prompt_id
    finally:
        if reference_filename and cleanup:
            remove_reference_image(reference_filename)
        elif reference_filename:
            logger.warning("Retaining ComfyUI input %s because the generation job may still be running", reference_filename)


def request_params():
    if request.mimetype == "multipart/form-data":
        data = request.form.to_dict()
        for key in ("width", "height", "steps", "seed"):
            if key in data:
                try:
                    data[key] = int(data[key])
                except ValueError as exc:
                    raise ValueError(f"{key} must be an integer.") from exc
        if "cfg" in data:
            try:
                data["cfg"] = float(data["cfg"])
            except ValueError as exc:
                raise ValueError("cfg must be a number.") from exc
        image = request.files.get("reference_image")
        if image and image.filename:
            return validate(data, image)
        return validate(data)
    return validate(request.get_json(silent=True))


@app.get("/")
def index():
    return app.send_static_file("index.html")


@app.get("/crop")
def crop_page():
    return app.send_static_file("crop.html")


@app.post("/api/caption")
def api_caption():
    image = request.files.get("reference_image")
    if not image or not image.filename:
        return jsonify(error="Select a reference image to describe."), 400
    try:
        image_bytes, extension = validate_reference_image(image)
    except ValueError as exc:
        return jsonify(error=str(exc)), 400
    try:
        return jsonify(prompt=caption_image(image_bytes, extension))
    except (urllib.error.URLError, TimeoutError, RuntimeError, OSError, KeyError, ValueError) as exc:
        logger.exception("Image captioning failed")
        return jsonify(error=str(exc)), 502


@app.post("/api/crop")
def api_crop():
    image_file = request.files.get("image")
    if not image_file or not image_file.filename:
        return jsonify(error="Select an image to crop."), 400
    filename = request.form.get("filename") or f"crop-{uuid.uuid4().hex}.png"
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,119}\.png", filename):
        return jsonify(error="filename must be a simple .png name containing letters, digits, underscores or hyphens."), 400
    try:
        coordinates = [int(request.form[key]) for key in ("x", "y", "width", "height")]
    except (KeyError, ValueError):
        return jsonify(error="Crop coordinates and dimensions must be integers."), 400
    x, y, width, height = coordinates
    try:
        with Image.open(image_file.stream) as image:
            if image.format not in {"PNG", "JPEG", "WEBP"}:
                raise ValueError("Image must be a PNG, JPEG, or WebP image.")
            if image.width * image.height > 40_000_000:
                raise ValueError("Image must be no larger than 40 megapixels.")
            image = ImageOps.exif_transpose(image)
            if x < 0 or y < 0 or width <= 0 or height <= 0 or x + width > image.width or y + height > image.height:
                raise ValueError("Crop must be within the image and have positive dimensions.")
            cropped = image.crop((x, y, x + width, y + height))
    except (Image.DecompressionBombError, UnidentifiedImageError, OSError):
        return jsonify(error="Image must be a valid PNG, JPEG, or WebP image."), 400
    except ValueError as exc:
        return jsonify(error=str(exc)), 400

    target = OUTPUT / filename
    created = False
    try:
        OUTPUT.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as output:
            created = True
            cropped.save(output, format="PNG")
    except FileExistsError:
        return jsonify(error="An image with that name already exists."), 409
    except OSError:
        if created:
            try:
                target.unlink(missing_ok=True)
            except OSError:
                logger.exception("Could not remove incomplete file %s", target)
        logger.exception("Could not save cropped image")
        return jsonify(error="Could not save cropped image."), 500
    return jsonify(filename=filename, path=str(target), image_url="/api/images/" + filename), 201


@app.post("/api/generate")
def api_generate():
    try:
        params = request_params()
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
                if "reference_image_name" in params:
                    prompt_file.write(f"\nReference image: {params['reference_image_name']}\nIP-Adapter weight: 0.8\n")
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
    app.run(host="127.0.0.1", port=5006, threaded=True)
