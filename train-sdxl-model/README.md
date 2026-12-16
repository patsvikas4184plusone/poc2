# SDXL LoRA training workspace

The local application in `../appln-to-train-sdxl-model` collects images and
descriptions, snapshots them for each run, and trains an SDXL UNet LoRA. It
does not modify the original SDXL weights. Setup copies the existing FP16
weights from `../photomaker-sdxl-video/models/sdxl` into this workspace,
requiring approximately 7 GB of additional disk space.

## Setup

From the repository root, create a separate environment using the existing
shared environment's PyTorch/CUDA installation, and install the pinned training
dependencies:

```bash
python3 -m venv --system-site-packages train-sdxl-model/.venv
printf '%s\n' /home/azureuser/code/common-virtual-env/lib/python3.12/site-packages > train-sdxl-model/.venv/lib/python3.12/site-packages/shared-pytorch.pth
train-sdxl-model/.venv/bin/python -m pip install -r train-sdxl-model/requirements.txt
train-sdxl-model/.venv/bin/python train-sdxl-model/setup_model.py
```

Setup requires internet access. It checks the original weights' Hugging Face
download metadata, downloads the matching SDXL configs/tokenizers and the
Diffusers SDXL LoRA training script at pinned revisions, and copies and
verifies the weights.
It does not upload your images. Review the [SDXL license](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0)
and ensure you have rights to use the training images.

## Run

```bash
train-sdxl-model/.venv/bin/python appln-to-train-sdxl-model/app.py
```

Open http://127.0.0.1:5007/, upload images with descriptions, and start a job.
The app is intended for trusted local use and has no authentication; **do not
expose it to a network**. It accepts PNG, JPEG, and WebP files up to 16 MB and
40 megapixels. Write captions describing each image consistently. Training a
useful adapter generally requires multiple representative images; one image or
one step is only a smoke test.

The default is 500 steps, rank 4, 512px center crops, FP16, AdamW,
batch size 1, and gradient checkpointing for the 12 GB GPU. Results and
memory requirements vary; stop other GPU workloads before starting. Check the
job log in the UI for errors, including out-of-memory errors. Only one job may
run at a time. Each job snapshots the images and captions at start; later
uploads and removals affect only future jobs. Images are never sent to a remote
service.

Datasets are stored under `datasets/images/`. Each run has its own dataset,
`training.log`, and `status.json` under `runs/<job-id>/`. A successful run
produces `runs/<job-id>/output/pytorch_lora_weights.safetensors`. To use it
in ComfyUI, copy the file to `comfyui_ipadapter_sdxl/ComfyUI/models/loras/`
and load it with a LoRA loader in a workflow using the same SDXL base model.
The existing prompt app does not automatically load trained LoRAs.

The app can be restarted while a job runs. If a job is interrupted, its status
will show `interrupted`; start a new job to retry. Checkpoints/resume and job
cancellation are not supported. Data, environments, and outputs are ignored by
Git. Back them up separately if needed.
