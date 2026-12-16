"""Prepare a Diffusers model directory around the existing SDXL weights."""

import hashlib
import shutil
from pathlib import Path
from urllib.request import urlretrieve

from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / "photomaker-sdxl-video" / "models" / "sdxl"
MODEL = ROOT / "model"
REVISION = "462165984030d82259a11f4367a4eed129e94a7b"
TRAINER_REVISION = "b71269675ec1b85193107a691dd35c308e46f0a5"
WEIGHTS = {
    "unet/diffusion_pytorch_model.fp16.safetensors",
    "vae/diffusion_pytorch_model.fp16.safetensors",
    "text_encoder/model.fp16.safetensors",
    "text_encoder_2/model.fp16.safetensors",
}


def main():
    for name in sorted(WEIGHTS):
        source = SOURCE / name
        if not source.is_file():
            raise FileNotFoundError(f"Missing original SDXL weight: {source}")
        metadata = SOURCE / ".cache" / "huggingface" / "download" / f"{name}.metadata"
        if not metadata.is_file() or metadata.read_text().splitlines()[0] != REVISION:
            raise ValueError(f"Cannot verify the original SDXL revision for {source}")

    snapshot_download(
        "stabilityai/stable-diffusion-xl-base-1.0",
        revision=REVISION,
        local_dir=MODEL,
        allow_patterns=["*.json", "*.txt", "*.merges", "*.vocab"],
    )
    for name in sorted(WEIGHTS):
        source = SOURCE / name
        target = MODEL / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.is_file() and not target.is_symlink():
            if target.stat().st_size != source.stat().st_size:
                raise ValueError(f"Existing model weight has the wrong size: {target}")
            continue
        if target.is_symlink() and target.resolve() != source.resolve():
            raise FileExistsError(f"Refusing to overwrite {target}")
        temporary = target.with_suffix(".copying")
        if temporary.exists():
            raise FileExistsError(f"Remove incomplete copy before retrying: {temporary}")
        print(f"Copying {source} to {target}", flush=True)
        try:
            shutil.copyfile(source, temporary)
            metadata = SOURCE / ".cache" / "huggingface" / "download" / f"{name}.metadata"
            expected_hash = metadata.read_text().splitlines()[1]
            with temporary.open("rb") as file:
                actual_hash = hashlib.file_digest(file, "sha256").hexdigest()
            if actual_hash != expected_hash:
                raise ValueError(f"Checksum mismatch for {source}")
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)

    trainer = ROOT / "trainer" / "train_text_to_image_lora_sdxl.py"
    trainer.parent.mkdir(parents=True, exist_ok=True)
    if not trainer.exists():
        url = (
            "https://raw.githubusercontent.com/huggingface/diffusers/"
            f"{TRAINER_REVISION}/examples/text_to_image/train_text_to_image_lora_sdxl.py"
        )
        temporary = trainer.with_suffix(".download")
        try:
            urlretrieve(url, temporary)
            temporary.replace(trainer)
        finally:
            temporary.unlink(missing_ok=True)
    print(f"Prepared model at {MODEL}\nTrainer: {trainer}")


if __name__ == "__main__":
    main()
