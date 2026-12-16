import fcntl
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("training_app", ROOT / "app.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
HEADERS = {"X-Requested-With": "sdxl-training"}


def image_bytes():
    data = io.BytesIO()
    Image.new("RGB", (16, 16), "red").save(data, format="PNG")
    data.seek(0)
    return data


class AppTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        for name, value in (("DATASET", root / "data"), ("RUNS", root / "runs"), ("TRAIN", root / "training")):
            p = patch.object(module, name, value)
            p.start()
            self.addCleanup(p.stop)
        (module.TRAIN / "trainer").mkdir(parents=True)
        (module.TRAIN / "trainer" / "train_text_to_image_lora_sdxl.py").touch()
        (module.TRAIN / "model" / "tokenizer").mkdir(parents=True)
        (module.TRAIN / "model" / "tokenizer" / "tokenizer_config.json").touch()
        self.client = module.app.test_client()

    def upload(self, caption="a red square"):
        return self.client.post("/api/images", data={"image": (image_bytes(), "test.png"), "caption": caption}, headers=HEADERS)

    def test_upload_and_list(self):
        result = self.upload()
        self.assertEqual(result.status_code, 201)
        self.assertEqual(self.client.get("/api/images").json[0]["caption"], "a red square")
        response = self.client.get("/api/images/" + result.json["id"])
        self.assertEqual(response.status_code, 200)
        response.close()
        self.assertEqual(self.client.get("/api/images/not-valid").status_code, 400)

    def test_invalid_upload_and_csrf(self):
        self.assertEqual(self.upload(" ").status_code, 400)
        self.assertEqual(self.client.post("/api/images", data={"image": (io.BytesIO(b"bad"), "a.png"), "caption": "x"}, headers=HEADERS).status_code, 400)
        self.assertEqual(self.client.post("/api/jobs", json={"steps": 1}).status_code, 403)
        self.assertEqual(self.client.post("/api/jobs", json={"steps": 1}, headers={**HEADERS, "Origin": "https://evil.example"}).status_code, 403)

    def test_remove_training_example(self):
        sample = self.upload().json["id"]
        self.assertEqual(self.client.delete("/api/images/" + sample).status_code, 403)
        self.assertEqual(self.client.delete("/api/images/invalid", headers=HEADERS).status_code, 400)
        self.assertEqual(self.client.delete("/api/images/" + sample, headers=HEADERS).status_code, 200)
        self.assertEqual(self.client.get("/api/images").json, [])
        self.assertEqual(self.client.delete("/api/images/" + sample, headers=HEADERS).status_code, 404)

    def test_training_requires_data_and_valid_steps(self):
        self.assertEqual(self.client.post("/api/jobs", json={"steps": 1}, headers=HEADERS).status_code, 400)
        for steps in (True, 0, 10001, "1"):
            self.assertEqual(self.client.post("/api/jobs", json={"steps": steps}, headers=HEADERS).status_code, 400)

    def test_start_creates_immutable_imagefolder_snapshot(self):
        sample = self.upload().json
        with patch.object(module.subprocess, "Popen") as process:
            response = self.client.post("/api/jobs", json={"steps": 2}, headers=HEADERS)
        self.assertEqual(response.status_code, 202)
        process.assert_called_once()
        folder = module.RUNS / response.json["id"] / "dataset"
        self.assertTrue((folder / (sample["id"] + ".png")).is_file())
        self.assertEqual(json.loads((folder / "metadata.jsonl").read_text()), {"file_name": sample["id"] + ".png", "text": "a red square"})
        (module.DATASET / sample["id"] / "caption.txt").write_text("changed")
        self.assertIn("a red square", (folder / "metadata.jsonl").read_text())
        self.assertEqual(self.client.get("/api/jobs").json[0]["state"], "interrupted")

    def test_busy_lock_is_rejected(self):
        self.upload()
        module.RUNS.mkdir(parents=True)
        with (module.RUNS / ".training.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.assertEqual(self.client.post("/api/jobs", json={"steps": 1}, headers=HEADERS).status_code, 409)

    def test_unprepared_model_is_rejected(self):
        (module.TRAIN / "trainer" / "train_text_to_image_lora_sdxl.py").unlink()
        self.assertEqual(self.client.post("/api/jobs", json={"steps": 1}, headers=HEADERS).status_code, 400)


if __name__ == "__main__":
    unittest.main()
