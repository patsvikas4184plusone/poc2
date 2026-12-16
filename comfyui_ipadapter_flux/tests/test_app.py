import importlib.util
import io
import json
import tempfile
import unittest
from html.parser import HTMLParser
from pathlib import Path
from unittest.mock import patch

from PIL import Image
from werkzeug.datastructures import FileStorage

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("flux_app", ROOT / "app.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        patcher = patch.object(module, "OUTPUT", Path(self.directory.name))
        patcher.start()
        self.addCleanup(patcher.stop)
        self.client = module.app.test_client()

    def test_validation(self):
        cases = [
            {}, {"prompt": "  "}, {"prompt": "hello", "filename": "../bad.png"},
            {"prompt": "hello", "width": 513}, {"prompt": "hello", "width": 1536, "height": 1536},
            {"prompt": "hello", "steps": True}, {"prompt": "hello", "cfg": float("nan")},
            {"prompt": "hello", "unknown": 1},
        ]
        for case in cases:
            with self.subTest(case=case):
                self.assertEqual(self.client.post("/api/generate", json=case).status_code, 400)

    def test_output_and_collision(self):
        png = b"\x89PNG\r\n\x1a\nexample"
        with patch.object(module, "generate", return_value=(png, "job")) as generate:
            response = self.client.post("/api/generate", json={"prompt": " forest ", "negative_prompt": "text\nwatermark", "filename": "forest.png", "seed": 12})
            self.assertEqual(response.status_code, 201)
            self.assertEqual(response.json["seed"], 12)
            self.assertEqual((module.OUTPUT / "forest.png").read_bytes(), png)
            prompt_file = module.OUTPUT / "forest.txt"
            self.assertEqual(response.json["prompt_path"], str(prompt_file))
            self.assertEqual(prompt_file.read_text(encoding="utf-8"), "Prompt:\nforest\n\nNegative prompt:\ntext\nwatermark\n")
            image_response = self.client.get("/api/images/forest.png")
            self.assertEqual(image_response.data, png)
            image_response.close()
            self.assertEqual(self.client.post("/api/generate", json={"prompt": "forest", "filename": "forest.png"}).status_code, 409)
            self.assertEqual(generate.call_count, 1)

    def test_failure_removes_reserved_file(self):
        with patch.object(module, "generate", side_effect=RuntimeError("failed")):
            response = self.client.post("/api/generate", json={"prompt": "forest", "filename": "failed.png"})
        self.assertEqual(response.status_code, 502)
        self.assertFalse((module.OUTPUT / "failed.png").exists())
        self.assertFalse((module.OUTPUT / "failed.txt").exists())

    def test_existing_prompt_is_preserved(self):
        prompt_file = module.OUTPUT / "forest.txt"
        prompt_file.write_text("existing", encoding="utf-8")
        with patch.object(module, "generate") as generate:
            response = self.client.post("/api/generate", json={"prompt": "forest", "filename": "forest.png"})
        self.assertEqual(response.status_code, 409)
        self.assertEqual(prompt_file.read_text(encoding="utf-8"), "existing")
        self.assertFalse((module.OUTPUT / "forest.png").exists())
        generate.assert_not_called()

    def test_automatic_filename_has_matching_prompt(self):
        with patch.object(module, "generate", return_value=(b"image", "job")):
            response = self.client.post("/api/generate", json={"prompt": "forest"})
        self.assertEqual(response.status_code, 201)
        self.assertEqual(Path(response.json["path"]).with_suffix(".txt"), Path(response.json["prompt_path"]))
        self.assertEqual(Path(response.json["prompt_path"]).read_text(encoding="utf-8"), "Prompt:\nforest\n\nNegative prompt:\n\n")

    def test_sidecar_write_failure_removes_both_files(self):
        real_open = Path.open

        class FailingWriter:
            def __init__(self, file):
                self.file = file

            def __enter__(self):
                return self

            def __exit__(self, *args):
                self.file.close()

            def write(self, text):
                raise OSError("disk write failed")

        def open_file(path, *args, **kwargs):
            file = real_open(path, *args, **kwargs)
            return FailingWriter(file) if path.name == "forest.txt" else file

        with patch.object(Path, "open", open_file), patch.object(module, "generate", return_value=(b"image", "job")):
            response = self.client.post("/api/generate", json={"prompt": "forest", "filename": "forest.png"})
        self.assertEqual(response.status_code, 502)
        self.assertFalse((module.OUTPUT / "forest.png").exists())
        self.assertFalse((module.OUTPUT / "forest.txt").exists())

    def test_workflow_and_history(self):
        params = module.validate({"prompt": "forest", "seed": 2})
        history = {"job": {"status": {"status_str": "success", "completed": True},
                           "outputs": {"7": {"images": [{"filename": "a.png", "subfolder": "", "type": "temp"}]}}}}
        png = b"\x89PNG\r\n\x1a\nimage"
        with patch.object(module, "comfy_request", side_effect=[json.dumps({"prompt_id": "job"}).encode(),
                                                                 json.dumps(history).encode(), png]) as call:
            self.assertEqual(module.generate(params), (png, "job"))
            graph = call.call_args_list[0].args[1]["prompt"]
            self.assertEqual(graph["1"]["inputs"]["ckpt_name"], "flux1-dev-fp8.safetensors")
            self.assertEqual(graph["2"]["inputs"]["text"], "forest")
            self.assertEqual(graph["5"]["inputs"]["seed"], 2)
            self.assertEqual(graph["4"]["class_type"], "EmptySD3LatentImage")
            self.assertEqual(graph["11"]["inputs"], {"conditioning": ["2", 0], "guidance": 3.5})
            self.assertEqual(graph["5"]["inputs"]["cfg"], 3.5)
            self.assertEqual(graph["5"]["inputs"]["positive"], ["11", 0])

    def test_text_to_image_form_and_multipart_workflow(self):
        class Inputs(HTMLParser):
            def __init__(self):
                super().__init__()
                self.reference = None

            def handle_starttag(self, tag, attrs):
                attrs = dict(attrs)
                if tag == "input" and attrs.get("name") == "reference_image":
                    self.reference = attrs

        page = self.client.get("/")
        parser = Inputs()
        parser.feed(page.get_data(as_text=True))
        page.close()
        self.assertIsNotNone(parser.reference)
        self.assertNotIn("required", parser.reference)
        with patch.object(module, "generate", return_value=(b"image", "job")) as generate:
            response = self.client.post("/api/generate", data={
                "prompt": "forest", "negative_prompt": "text",
                "filename": "text-only.png",
            }, content_type="multipart/form-data")
        self.assertEqual(response.status_code, 201)
        params = generate.call_args.args[0]
        self.assertNotIn("reference_image_bytes", params)
        graph = module.workflow(params)
        self.assertEqual(graph["2"]["inputs"]["text"], "forest")
        self.assertEqual(graph["3"]["inputs"]["text"], "text")
        self.assertEqual(graph["5"]["inputs"]["model"], ["1", 0])
        self.assertNotIn("10", graph)
        self.assertEqual((module.OUTPUT / "text-only.txt").read_text(encoding="utf-8"),
                         "Prompt:\nforest\n\nNegative prompt:\ntext\n")

    def test_ipadapter_workflow_uses_reference_image_and_prompt(self):
        params = module.validate({"prompt": "forest", "seed": 2})
        params["reference_image"] = "ipadapter-reference.png"
        graph = module.workflow(params)
        self.assertEqual(graph["8"], {
            "class_type": "LoadImage",
            "inputs": {"image": "ipadapter-reference.png"},
        })
        self.assertEqual(graph["9"]["class_type"], "IPAdapterFluxLoader")
        self.assertEqual(graph["9"]["inputs"]["ipadapter"], "ip-adapter.bin")
        self.assertEqual(graph["9"]["inputs"]["clip_vision"], "google/siglip-so400m-patch14-384")
        self.assertEqual(graph["9"]["inputs"]["provider"], "cuda")
        self.assertEqual(graph["10"]["class_type"], "ApplyIPAdapterFlux")
        self.assertEqual(graph["10"]["inputs"]["ipadapter_flux"], ["9", 0])
        self.assertEqual(graph["10"]["inputs"]["weight"], 0.8)
        self.assertEqual(graph["10"]["inputs"]["image"], ["8", 0])
        self.assertEqual(graph["5"]["inputs"]["model"], ["10", 0])
        self.assertEqual(graph["2"]["inputs"]["text"], "forest")

    def test_generate_uploads_reference_and_cleans_temporary_copy(self):
        image_bytes = io.BytesIO()
        Image.new("RGB", (2, 2), "white").save(image_bytes, format="PNG")
        image_bytes.seek(0)
        params = module.validate({"prompt": "forest"}, FileStorage(stream=image_bytes, filename="style.png"))
        root = Path(self.directory.name)
        input_directory = root / "ComfyUI" / "input"
        input_directory.mkdir(parents=True)
        temporary_image = input_directory / "reference.png"
        temporary_image.write_bytes(b"uploaded")
        history = {"job": {"status": {"status_str": "success", "completed": True},
                           "outputs": {"7": {"images": [{"filename": "a.png", "subfolder": "", "type": "temp"}]}}}}
        with patch.object(module, "ROOT", root), \
             patch.object(module, "upload_reference_image", return_value="reference.png") as upload, \
             patch.object(module, "comfy_request", side_effect=[
                 b'{"prompt_id":"job"}', json.dumps(history).encode(), b"\x89PNG\r\n\x1a\nresult",
             ]) as comfy:
            result = module.generate(params)
        self.assertEqual(result, (b"\x89PNG\r\n\x1a\nresult", "job"))
        upload.assert_called_once_with(params["reference_image_bytes"], "png")
        graph = comfy.call_args_list[0].args[1]["prompt"]
        self.assertEqual(graph["8"]["inputs"]["image"], "reference.png")
        self.assertFalse(temporary_image.exists())

    def test_generate_retains_input_when_job_may_still_run(self):
        params = module.validate({"prompt": "forest"})
        params.update(reference_image_bytes=b"image", reference_image_ext="png")
        for error_from in ("submission", "wait"):
            with self.subTest(error_from=error_from), \
                 patch.object(module, "upload_reference_image", return_value="reference.png"), \
                 patch.object(module, "remove_reference_image") as cleanup, \
                 patch.object(module, "comfy_request", side_effect=OSError("lost") if error_from == "submission" else None,
                              return_value=b'{"prompt_id":"job"}'), \
                 patch.object(module, "wait_for_comfy", side_effect=TimeoutError("timeout")):
                with self.assertRaises((OSError, TimeoutError)):
                    module.generate(params)
                cleanup.assert_not_called()

    def test_uploaded_reference_image_and_prompt_are_saved(self):
        reference = io.BytesIO()
        Image.new("RGB", (2, 2), "white").save(reference, format="PNG")
        reference.seek(0)
        with patch.object(module, "generate", return_value=(b"\x89PNG\r\n\x1a\nresult", "job")) as generate:
            response = self.client.post("/api/generate", data={
                "prompt": "forest",
                "filename": "forest.png",
                "reference_image": (reference, "../style.png"),
            }, content_type="multipart/form-data")
        self.assertEqual(response.status_code, 201)
        self.assertEqual(generate.call_args.args[0]["reference_image_name"], "style.png")
        prompt_file = module.OUTPUT / "forest.txt"
        self.assertIn("Prompt:\nforest\n", prompt_file.read_text(encoding="utf-8"))
        self.assertIn("Reference image: style.png\nIP-Adapter weight: 0.8\n",
                      prompt_file.read_text(encoding="utf-8"))
        self.assertEqual((module.OUTPUT / "forest.png").read_bytes(), b"\x89PNG\r\n\x1a\nresult")

    def test_invalid_reference_image_is_rejected(self):
        response = self.client.post("/api/generate", data={
            "prompt": "forest",
            "reference_image": (io.BytesIO(b"not an image"), "reference.png"),
        }, content_type="multipart/form-data")
        self.assertEqual(response.status_code, 400)
        self.assertIn("reference_image", response.json["error"])

    def test_caption_endpoint_returns_editable_prompt(self):
        image = io.BytesIO()
        Image.new("RGB", (2, 2), "white").save(image, format="PNG")
        image.seek(0)
        with patch.object(module, "caption_image", return_value="A white square.") as caption:
            response = self.client.post("/api/caption", data={
                "reference_image": (image, "reference.png"),
            })
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json, {"prompt": "A white square."})
        self.assertEqual(caption.call_args.args[1], "png")
        self.assertTrue(caption.call_args.args[0].startswith(b"\x89PNG"))

    def test_caption_endpoint_rejects_bad_image_and_reports_errors(self):
        self.assertEqual(self.client.post("/api/caption").status_code, 400)
        response = self.client.post("/api/caption", data={
            "reference_image": (io.BytesIO(b"bad"), "reference.png"),
        })
        self.assertEqual(response.status_code, 400)
        image = io.BytesIO()
        Image.new("RGB", (1, 1)).save(image, format="PNG")
        image.seek(0)
        with patch.object(module, "caption_image", side_effect=RuntimeError("missing node")):
            response = self.client.post("/api/caption", data={
                "reference_image": (image, "reference.png"),
            })
        self.assertEqual(response.status_code, 502)
        self.assertIn("missing node", response.json["error"])

    def test_caption_workflow_and_cleanup(self):
        root = Path(self.directory.name)
        input_directory = root / "ComfyUI" / "input"
        input_directory.mkdir(parents=True)
        temporary_image = input_directory / "reference.png"
        temporary_image.write_bytes(b"uploaded")
        history = {"job": {"status": {"status_str": "success", "completed": True},
                           "outputs": {"4": {"text": [" A forest. "]}}}}
        with patch.object(module, "ROOT", root), \
             patch.object(module, "upload_reference_image", return_value="reference.png") as upload, \
             patch.object(module, "comfy_request", side_effect=[
                 b'{"prompt_id":"job"}', json.dumps(history).encode(),
             ]) as comfy:
            self.assertEqual(module.caption_image(b"image", "png"), "A forest.")
        upload.assert_called_once_with(b"image", "png")
        graph = comfy.call_args_list[0].args[1]["prompt"]
        self.assertEqual(graph["1"]["inputs"]["image"], "reference.png")
        self.assertEqual(graph["2"]["inputs"]["model"], "microsoft/Florence-2-base")
        self.assertEqual(graph["2"]["inputs"]["attention"], "sdpa")
        self.assertEqual(graph["3"]["inputs"]["task"], "more_detailed_caption")
        self.assertEqual(graph["4"]["inputs"]["text"], ["3", 2])
        self.assertFalse(temporary_image.exists())

    def test_caption_rejects_empty_output_and_cleans_input(self):
        history = {"job": {"status": {"status_str": "success", "completed": True},
                           "outputs": {"4": {"text": [" "]}}}}
        with patch.object(module, "upload_reference_image", return_value="reference.png"), \
             patch.object(module, "remove_reference_image") as cleanup, \
             patch.object(module, "comfy_request", side_effect=[
                 b'{"prompt_id":"job"}', json.dumps(history).encode(),
             ]):
            with self.assertRaisesRegex(RuntimeError, "empty or invalid"):
                module.caption_image(b"image", "png")
        cleanup.assert_called_once_with("reference.png")

    def test_caption_retains_input_when_job_times_out(self):
        with patch.object(module, "upload_reference_image", return_value="reference.png"), \
             patch.object(module, "remove_reference_image") as cleanup, \
             patch.object(module, "comfy_request", return_value=b'{"prompt_id":"job"}'), \
             patch.object(module, "wait_for_comfy", side_effect=TimeoutError("timeout")):
            with self.assertRaises(TimeoutError):
                module.caption_image(b"image", "png")
        cleanup.assert_not_called()

    def test_caption_retains_input_if_submission_response_is_lost(self):
        with patch.object(module, "upload_reference_image", return_value="reference.png"), \
             patch.object(module, "remove_reference_image") as cleanup, \
             patch.object(module, "comfy_request", side_effect=OSError("connection lost")):
            with self.assertRaises(OSError):
                module.caption_image(b"image", "png")
        cleanup.assert_not_called()

    def test_prompt_text_output_node(self):
        node_spec = importlib.util.spec_from_file_location(
            "prompt_text_output", ROOT / "prompt_text_output" / "__init__.py")
        node_module = importlib.util.module_from_spec(node_spec)
        node_spec.loader.exec_module(node_module)
        node = node_module.NODE_CLASS_MAPPINGS["PromptTextOutput"]()
        self.assertTrue(node.OUTPUT_NODE)
        self.assertEqual(node.output("caption"), {"ui": {"text": ["caption"]}})

    def test_crop_saves_selected_pixels_without_overwriting(self):
        source = Image.new("RGB", (4, 3), "red")
        source.putpixel((2, 1), (0, 0, 255))

        def upload():
            image = io.BytesIO()
            source.save(image, format="PNG")
            image.seek(0)
            return {"image": (image, "source.png"), "x": "1", "y": "1",
                    "width": "2", "height": "1", "filename": "cropped.png"}

        response = self.client.post("/api/crop", data=upload())
        self.assertEqual(response.status_code, 201)
        self.assertEqual(response.json["path"], str(module.OUTPUT / "cropped.png"))
        with Image.open(module.OUTPUT / "cropped.png") as cropped:
            self.assertEqual(cropped.size, (2, 1))
            self.assertEqual(list(cropped.getdata()), [(255, 0, 0), (0, 0, 255)])
        saved = (module.OUTPUT / "cropped.png").read_bytes()
        self.assertEqual(self.client.post("/api/crop", data=upload()).status_code, 409)
        self.assertEqual((module.OUTPUT / "cropped.png").read_bytes(), saved)
        image_response = self.client.get(response.json["image_url"])
        self.assertEqual(image_response.data, saved)
        image_response.close()
        page = self.client.get("/crop")
        self.assertEqual(page.status_code, 200)
        page.close()

    def test_crop_applies_exif_orientation(self):
        source = Image.new("RGB", (3, 2), "red")
        source.putpixel((0, 1), (0, 0, 255))
        exif = Image.Exif()
        exif[274] = 6
        image = io.BytesIO()
        source.save(image, format="PNG", exif=exif)
        image.seek(0)
        response = self.client.post("/api/crop", data={
            "image": (image, "source.png"), "x": "0", "y": "0", "width": "1", "height": "1",
        })
        self.assertEqual(response.status_code, 201)
        with Image.open(module.OUTPUT / response.json["filename"]) as cropped:
            self.assertEqual(cropped.getpixel((0, 0)), (0, 0, 255))

    def test_crop_rejects_invalid_input(self):
        def upload(**changes):
            image = io.BytesIO()
            Image.new("RGB", (4, 3)).save(image, format="PNG")
            image.seek(0)
            data = {"image": (image, "source.png"), "x": "0", "y": "0",
                    "width": "2", "height": "1"}
            data.update(changes)
            return data

        for changes in ({"x": "-1"}, {"width": "0"}, {"x": "3", "width": "2"},
                        {"height": "no"}, {"filename": "../bad.png"},
                        {"image": (io.BytesIO(b"invalid"), "bad.png")}):
            with self.subTest(changes=changes):
                self.assertEqual(self.client.post("/api/crop", data=upload(**changes)).status_code, 400)
        self.assertEqual(self.client.post("/api/crop", data={}).status_code, 400)
        self.assertEqual(list(module.OUTPUT.iterdir()), [])

    def test_comfy_error_is_reported(self):
        params = module.validate({"prompt": "forest"})
        history = {"job": {"status": {"status_str": "error",
                                      "messages": [["execution_error", {"exception_message": "bad node"}]]}}}
        with patch.object(module, "comfy_request", side_effect=[b'{"prompt_id":"job"}', json.dumps(history).encode()]):
            with self.assertRaisesRegex(RuntimeError, "bad node"):
                module.generate(params)


if __name__ == "__main__":
    unittest.main()
