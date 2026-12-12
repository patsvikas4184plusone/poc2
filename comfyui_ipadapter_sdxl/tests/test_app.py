import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("sdxl_app", ROOT / "app.py")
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
            self.assertEqual(graph["1"]["inputs"]["model_path"], "sdxl")
            self.assertEqual(graph["2"]["inputs"]["text"], "forest")
            self.assertEqual(graph["5"]["inputs"]["seed"], 2)

    def test_comfy_error_is_reported(self):
        params = module.validate({"prompt": "forest"})
        history = {"job": {"status": {"status_str": "error",
                                      "messages": [["execution_error", {"exception_message": "bad node"}]]}}}
        with patch.object(module, "comfy_request", side_effect=[b'{"prompt_id":"job"}', json.dumps(history).encode()]):
            with self.assertRaisesRegex(RuntimeError, "bad node"):
                module.generate(params)


if __name__ == "__main__":
    unittest.main()
