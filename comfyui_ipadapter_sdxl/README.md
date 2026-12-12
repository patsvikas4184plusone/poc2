# Local SDXL image generator

This project runs a real ComfyUI workflow using the existing local SDXL base
model and exposes a simple prompt UI and HTTP API. The API saves PNGs in
`images-sdxl-prompt/image-repository/` with a same-name `.txt` file containing
the positive and negative prompts used. Existing files are never overwritten.
Images saved directly from ComfyUI's node editor do not use this API or its
sidecar files.
Inference runs locally. A CUDA GPU is recommended; the project was designed
for the existing 12 GB GPU.

## Setup

From the repository root, use the existing shared environment at
`/home/azureuser/code/common-virtual-env`. Clone the pinned ComfyUI release
if `images-sdxl-prompt/ComfyUI` does not already exist, then install its
dependencies into that environment. A CUDA-compatible PyTorch build is
required for GPU inference.

```bash
git clone --branch v0.48.0 --depth 1 https://github.com/Comfy-Org/ComfyUI.git images-sdxl-prompt/ComfyUI
/home/azureuser/code/common-virtual-env/bin/python -m pip install -r images-sdxl-prompt/ComfyUI/requirements.txt -r images-sdxl-prompt/requirements.txt
```

The existing model must be present at `photomaker-sdxl-video/models/sdxl/`
in Diffusers format, including its UNet, VAE and both text encoders. See
`photomaker-sdxl-video/README.md` for its download instructions and license.
`extra_model_paths.yaml` registers this model without copying it. Review SDXL
and ComfyUI licenses before commercial distribution.

## Run

Start ComfyUI in one terminal:

```bash
/home/azureuser/code/common-virtual-env/bin/python images-sdxl-prompt/ComfyUI/main.py --listen 127.0.0.1 --port 8188 --disable-auto-launch --disable-all-custom-nodes --disable-dynamic-vram --disable-cuda-malloc --extra-model-paths-config images-sdxl-prompt/extra_model_paths.yaml
```

Start the prompt UI and API in another terminal:

```bash
/home/azureuser/code/common-virtual-env/bin/python images-sdxl-prompt/app.py
```

Open **http://127.0.0.1:5005/** for the prompt form or
**http://127.0.0.1:8188/** for ComfyUI's node editor. Both servers are
intended for trusted local use only; neither endpoint provides authentication.
Do not expose them to the internet.

## API

`POST /api/generate` waits for generation to complete and returns JSON with
the filename, absolute image path, `prompt_path`, seed, ComfyUI prompt ID,
and a local image URL.
For example:

```bash
curl -sS http://127.0.0.1:5005/api/generate \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"A sunny forest clearing, colorful storybook 3D animation","negative_prompt":"people, text, watermark","filename":"forest_example.png","width":1344,"height":768,"steps":30,"cfg":7,"seed":42}'
```

Only `prompt` is required. The server chooses a unique filename and random
seed when omitted. `filename` must be a simple `.png` name; a conflict returns
409 if either the PNG or its same-name `.txt` file exists. Dimensions must be multiples of 64 between 512 and 1536, with an area at
most 1536 × 1024. Steps range from 1–100 and CFG from 1–20. A request can take
minutes and times out after 15 minutes; the queued ComfyUI job may continue
after a timeout. ComfyUI may also retain its temporary preview files. If the
API process is killed mid-generation, empty reserved files may need
manual cleanup.

Run the API tests with:

```bash
/home/azureuser/code/common-virtual-env/bin/python -m unittest discover -s images-sdxl-prompt/tests
```
