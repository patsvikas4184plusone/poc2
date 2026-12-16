# Local FLUX.1-dev image generator

This is a separate copy of the SDXL prompt app using FLUX.1-dev and the
InstantX Flux IP-Adapter. It keeps text-to-image, optional reference image,
positive and negative prompts, Florence-2 captioning, cropping, and the same
API and output directory. SDXL and Flux adapter weights are not interchangeable.

The app and ComfyUI listen only on localhost and have no authentication. Do
not expose them to the internet. This setup uses a separate ComfyUI installation
and ports 8189 and 5006 so it does not change the SDXL installation.

## Setup

The following commands are run from the repository root. They use a separate
virtual environment because the Flux adapter needs an older ComfyUI revision.
Do not point this app at the SDXL ComfyUI instance: the adapter's Flux model
patch is not compatible with arbitrary newer ComfyUI versions.

```bash
python3 -m venv comfyui_ipadapter_flux/.venv
comfyui_ipadapter_flux/.venv/bin/python -m pip install --upgrade pip
comfyui_ipadapter_flux/.venv/bin/python -m pip install torch==2.4.1 torchvision==0.19.1 torchaudio==2.4.1 --index-url https://download.pytorch.org/whl/cu121
git clone https://github.com/Comfy-Org/ComfyUI.git comfyui_ipadapter_flux/ComfyUI
git -C comfyui_ipadapter_flux/ComfyUI checkout 2fd9c1308a2c868459e5c9b70ad43b7085974d81
git clone https://github.com/Shakker-Labs/ComfyUI-IPAdapter-Flux.git comfyui_ipadapter_flux/ComfyUI/custom_nodes/ComfyUI-IPAdapter-Flux
git -C comfyui_ipadapter_flux/ComfyUI/custom_nodes/ComfyUI-IPAdapter-Flux checkout 2819b48e9838c8d704f3ca2ebedfeba2647dfcd6
git clone https://github.com/kijai/ComfyUI-Florence2.git comfyui_ipadapter_flux/ComfyUI/custom_nodes/ComfyUI-Florence2
git -C comfyui_ipadapter_flux/ComfyUI/custom_nodes/ComfyUI-Florence2 checkout 599ca4a40f9fa8a970b5c05e9fc44e698ce345e3
ln -s ../../prompt_text_output comfyui_ipadapter_flux/ComfyUI/custom_nodes/prompt_text_output
comfyui_ipadapter_flux/.venv/bin/python -m pip install -r comfyui_ipadapter_flux/ComfyUI/requirements.txt -r comfyui_ipadapter_flux/requirements.txt -r comfyui_ipadapter_flux/ComfyUI/custom_nodes/ComfyUI-IPAdapter-Flux/requirements.txt -r comfyui_ipadapter_flux/ComfyUI/custom_nodes/ComfyUI-Florence2/requirements.txt 'transformers==4.44.2' 'diffusers==0.31.0' 'peft==0.13.2' 'accelerate==0.34.2'
mkdir -p comfyui_ipadapter_flux/ComfyUI/models/checkpoints comfyui_ipadapter_flux/ComfyUI/models/ipadapter-flux
curl -fL 'https://huggingface.co/Comfy-Org/flux1-dev/resolve/main/flux1-dev-fp8.safetensors' -o comfyui_ipadapter_flux/ComfyUI/models/checkpoints/flux1-dev-fp8.safetensors
curl -fL 'https://huggingface.co/InstantX/FLUX.1-dev-IP-Adapter/resolve/main/ip-adapter.bin' -o comfyui_ipadapter_flux/ComfyUI/models/ipadapter-flux/ip-adapter.bin
```

These are large downloads. The FP8 checkpoint includes the Flux model, text
encoders, and VAE. The adapter downloads `google/siglip-so400m-patch14-384`
into the Hugging Face cache on the first reference-image request. Florence-2
downloads its model on the first caption request. Both require network access
on first use. This Florence-2 node executes model-provided Python code from
Hugging Face; use it only if you trust that model repository. Check the
[FLUX.1-dev license](https://huggingface.co/black-forest-labs/FLUX.1-dev/blob/main/LICENSE.md)
and [adapter license](https://huggingface.co/InstantX/FLUX.1-dev-IP-Adapter)
before use; they are non-commercial. A CUDA GPU is required for the reference-image adapter. The checkpoint, generation
settings, system RAM and GPU memory determine whether the workflow fits. On
the 12 GB A10 GPU, the launch command below reserves extra VRAM for the
adapter and uses low-VRAM model offloading. Other hardware may need different
settings or smaller images.

## Run

Start ComfyUI in one terminal:

```bash
comfyui_ipadapter_flux/.venv/bin/python comfyui_ipadapter_flux/ComfyUI/main.py --listen 127.0.0.1 --port 8189 --disable-auto-launch --disable-cuda-malloc --lowvram --reserve-vram 7
```

Start the app in another:

```bash
comfyui_ipadapter_flux/.venv/bin/python comfyui_ipadapter_flux/app.py
```

Open http://127.0.0.1:5006/ for generation and captioning, or
http://127.0.0.1:5006/crop for cropping. ComfyUI is at
http://127.0.0.1:8189/. Captioning creates an editable description, not the
original image prompt.

Flux guidance is fixed at 3.5. The CFG field sets true classifier-free
guidance, not Flux guidance: a negative prompt affects generation only when
CFG is above 1. The default CFG is 3.5; higher values can require more memory
and time. With a reference image the adapter weight is fixed at 0.8.

## API

The endpoints `/api/generate`, `/api/caption`, `/api/crop`, and
`/api/images/<filename>` have the same request and response formats as the
[SDXL app](../comfyui_ipadapter_sdxl/README.md#api), except the default
generation filename begins with `flux-` and default CFG is 3.5.

```bash
curl -sS http://127.0.0.1:5006/api/generate \
  -F 'prompt=A sunny forest clearing' -F 'negative_prompt=text, watermark' \
  -F 'reference_image=@reference.png' -F 'filename=flux_forest.png' \
  -F 'width=1024' -F 'height=1024' -F 'steps=30' -F 'cfg=3.5' -F 'seed=42'
```

The reference image is optional. Generation and caption requests time out
after 15 minutes; the ComfyUI job may continue. If submission or waiting
times out or disconnects, the uploaded input is retained in
`comfyui_ipadapter_flux/ComfyUI/input/` and can be removed after the job ends.
Outputs and prompt sidecars are saved without overwriting existing files in
the repository-root `image-repository/`.

Run API tests with:

```bash
comfyui_ipadapter_flux/.venv/bin/python -m unittest discover -s comfyui_ipadapter_flux/tests
```
