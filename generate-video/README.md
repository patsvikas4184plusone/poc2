# Generate a video from images

Create a silent MP4 from the PNG files in `../image-repository` whose names end
in `_video1.png`, `_video2.png`, etc. Numbers determine the order, regardless
of the filename prefix; gaps are allowed, but duplicate numbers are rejected.
Other files are ignored. Each image fills the landscape frame with a centered
crop and smoothly zooms in before the next image.

Install the requirements and run from the repository root:

```sh
python -m pip install -r generate-video/requirements.txt
python generate-video/generate_video.py
```

The default output is `generate-video/output/video.mp4`, with 5 seconds per
image at 960x540 and 25 fps. MoviePy requires FFmpeg with H.264 support.
Use `--duration`, `--fps`, `--width`, `--height`, or `--zoom` to adjust the
result; dimensions must be even and zoom must be greater than 1. Use `--images`
and `--output` to select other paths, and `--overwrite` to replace an existing
output. Run `python generate-video/generate_video.py --help` for all options.

Run the tests with:

```sh
python -m unittest discover -s generate-video/tests
```
