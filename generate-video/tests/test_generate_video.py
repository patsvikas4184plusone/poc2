import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np
from moviepy import VideoFileClip
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("generate_video", ROOT / "generate_video.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class GenerateVideoTests(unittest.TestCase):
    def test_numeric_order_and_ignored_files(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            for name in ("b_video10.png", "a_video2.png", "c_video1.png", "other.png"):
                (directory / name).touch()
            self.assertEqual(
                [path.name for path in module.find_images(directory)],
                ["c_video1.png", "a_video2.png", "b_video10.png"],
            )

    def test_duplicate_and_missing_images(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            with self.assertRaisesRegex(ValueError, "No images"):
                module.find_images(directory)
            (directory / "a_video1.png").touch()
            (directory / "b_video1.png").touch()
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                module.find_images(directory)

    def test_zoom_in_changes_crop(self):
        pixels = np.zeros((100, 100, 3), dtype=np.uint8)
        pixels[:, 40:60] = 255
        image = Image.fromarray(pixels)
        first = module.zoom_frame(image, 0, 2, 100, 100, 1.5)
        last = module.zoom_frame(image, 2, 2, 100, 100, 1.5)
        self.assertGreater(np.count_nonzero(last[50, :, 0]), np.count_nonzero(first[50, :, 0]))

    def test_render_sequence_and_dimensions(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            for number, color in ((1, "red"), (2, "blue")):
                Image.new("RGB", (80, 60), color).save(directory / f"image_video{number}.png")
            output = directory / "video.mp4"
            module.render(module.find_images(directory), output, duration=1, fps=4,
                          width=64, height=48)
            with VideoFileClip(str(output)) as video:
                self.assertEqual(video.size, [64, 48])
                self.assertAlmostEqual(video.duration, 2, places=1)
                first = video.get_frame(0.25).mean(axis=(0, 1))
                second = video.get_frame(1.25).mean(axis=(0, 1))
                self.assertGreater(first[0], first[2] + 100)
                self.assertGreater(second[2], second[0] + 100)

    def test_invalid_parameters(self):
        with self.assertRaisesRegex(ValueError, "Duration"):
            module.render([Path("unused")], Path("unused.mp4"), duration=float("nan"))
        with self.assertRaisesRegex(ValueError, "dimensions"):
            module.render([Path("unused")], Path("unused.mp4"), width=63)
        with self.assertRaisesRegex(ValueError, "Zoom"):
            module.render([Path("unused")], Path("unused.mp4"), zoom=1)


if __name__ == "__main__":
    unittest.main()
