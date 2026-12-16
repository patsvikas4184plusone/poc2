#!/usr/bin/env python3
"""Render a zooming slideshow from numbered PNG images."""

import argparse
import math
import re
import sys
import tempfile
from pathlib import Path

import numpy as np
from moviepy import VideoClip, concatenate_videoclips
from PIL import Image, ImageOps


ROOT = Path(__file__).resolve().parent
IMAGE_PATTERN = re.compile(r".+_video([1-9][0-9]*)\.png$", re.IGNORECASE)


def find_images(directory):
    if not directory.is_dir():
        raise ValueError(f"Image directory does not exist: {directory}")

    numbered = {}
    for path in directory.iterdir():
        match = IMAGE_PATTERN.fullmatch(path.name)
        if not path.is_file() or not match:
            continue
        number = int(match.group(1))
        if number in numbered:
            raise ValueError(
                f"Duplicate video number {number}: {numbered[number].name}, {path.name}"
            )
        numbered[number] = path
    if not numbered:
        raise ValueError(f"No images named *_videoN.png found in {directory}")
    return [numbered[number] for number in sorted(numbered)]


def zoom_frame(image, time, duration, width, height, zoom):
    progress = min(1.0, max(0.0, time / duration))
    progress = progress * progress * (3 - 2 * progress)
    scale = 1 + (zoom - 1) * progress
    source_width, source_height = image.size
    crop_width = min(source_width, source_height * width / height) / scale
    crop_height = crop_width * height / width
    left = (source_width - crop_width) / 2
    top = (source_height - crop_height) / 2
    frame = image.transform(
        (width, height),
        Image.Transform.EXTENT,
        (left, top, left + crop_width, top + crop_height),
        Image.Resampling.BILINEAR,
    )
    return np.asarray(frame)


def render(images, output, duration=5.0, fps=25, width=960, height=540, zoom=1.13):
    if not images:
        raise ValueError("At least one image is required")
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("Duration must be a positive finite number")
    if fps <= 0 or width <= 0 or height <= 0 or width % 2 or height % 2:
        raise ValueError("FPS must be positive and dimensions must be positive even numbers")
    if not math.isfinite(zoom) or zoom <= 1:
        raise ValueError("Zoom must be a finite number greater than 1")

    clips = []
    video = None
    try:
        for path in images:
            with Image.open(path) as source:
                oriented = ImageOps.exif_transpose(source)
                rgba = oriented.convert("RGBA")
                image = Image.new("RGB", rgba.size, "black")
                image.paste(rgba, mask=rgba.getchannel("A"))
            clips.append(
                VideoClip(
                    frame_function=lambda t, image=image: zoom_frame(
                        image, t, duration, width, height, zoom
                    ),
                    duration=duration,
                )
            )
        video = concatenate_videoclips(clips, method="chain")
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".render-", dir=output.parent) as temp:
            temporary_output = Path(temp) / "video.mp4"
            video.write_videofile(
                str(temporary_output), fps=fps, codec="libx264", audio=False,
                pixel_format="yuv420p",
            )
            temporary_output.replace(output)
    finally:
        if video is not None:
            video.close()
        for clip in clips:
            clip.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, default=ROOT.parent / "image-repository")
    parser.add_argument("--output", type=Path, default=ROOT / "output" / "video.mp4")
    parser.add_argument("--duration", type=float, default=5.0, help="Seconds per image")
    parser.add_argument("--fps", type=int, default=25)
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=540)
    parser.add_argument("--zoom", type=float, default=1.13, help="Final zoom scale (> 1)")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    try:
        images = find_images(args.images)
        if args.output.suffix.lower() != ".mp4":
            raise ValueError("Output must have an .mp4 extension")
        if args.output.exists() and not args.overwrite:
            raise ValueError(f"Output already exists: {args.output}; use --overwrite")
        print("Image sequence: " + ", ".join(path.name for path in images), flush=True)
        render(images, args.output, args.duration, args.fps, args.width, args.height, args.zoom)
    except (ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(f"Video saved to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
