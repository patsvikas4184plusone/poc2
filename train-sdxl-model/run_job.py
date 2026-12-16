"""Run a single training job and persist its result."""

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def write_status(path, status):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(status), encoding="utf-8")
    temp.replace(path)


def main():
    job = Path(sys.argv[1]).resolve()
    steps = int(sys.argv[2])
    lock_fd = int(sys.argv[3])
    status_path = job / "status.json"
    status = {"state": "running", "steps": steps}
    write_status(status_path, status)
    command = [
        sys.executable, str(ROOT / "trainer" / "train_text_to_image_lora_sdxl.py"),
        "--pretrained_model_name_or_path", str(ROOT / "model"),
        "--variant", "fp16",
        "--train_data_dir", str(job / "dataset"),
        "--output_dir", str(job / "output"),
        "--caption_column", "text",
        "--resolution", "512",
        "--center_crop",
        "--train_batch_size", "1",
        "--gradient_accumulation_steps", "1",
        "--gradient_checkpointing",
        "--mixed_precision", "fp16",
        "--max_train_steps", str(steps),
        "--learning_rate", "1e-4",
        "--lr_scheduler", "constant",
        "--lr_warmup_steps", "0",
        "--checkpointing_steps", str(steps + 1),
        "--seed", "42",
        "--report_to", "tensorboard",
    ]
    try:
        with (job / "training.log").open("a", encoding="utf-8") as log:
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT, check=False, pass_fds=(lock_fd,))
        output = job / "output" / "pytorch_lora_weights.safetensors"
        status.update(
            state="completed" if result.returncode == 0 and output.is_file() else "failed",
            returncode=result.returncode,
        )
        if result.returncode == 0 and not output.is_file():
            status["error"] = "Trainer exited successfully without saving LoRA weights."
    except OSError as exc:
        status.update(state="failed", error=str(exc))
    finally:
        write_status(status_path, status)
        os.close(lock_fd)


if __name__ == "__main__":
    main()
