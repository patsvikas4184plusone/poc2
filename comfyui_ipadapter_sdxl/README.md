# Local SDXL image generator

This project runs a real ComfyUI workflow using the existing local SDXL base
model and exposes a simple prompt UI and HTTP API. The UI supports text-to-image
generation with positive and negative prompts, and an optional reference image
for IP-Adapter generation. Generated PNGs are saved in
the repository-root `image-repository/` with a same-name `.txt` sidecar
containing the prompts and reference image name. Existing files are never overwritten.
Images saved directly from ComfyUI's node editor do not use this API or its
sidecar files.
Inference runs locally. A CUDA GPU is recommended; the project was designed
for the existing 12 GB GPU.

## Setup

From the repository root, use the existing shared environment at
`/home/azureuser/code/common-virtual-env`. Clone the pinned ComfyUI release
if `comfyui_ipadapter_sdxl/ComfyUI` does not already exist, then install its
dependencies into that environment. Install ComfyUI_IPAdapter_plus and its
SDXL weights as shown below. Install the Florence-2 custom nodes and the local
text output node to enable image-to-prompt captioning. A CUDA-compatible
PyTorch build is required for GPU inference.

```bash
git clone --branch v0.48.0 --depth 1 https://github.com/Comfy-Org/ComfyUI.git comfyui_ipadapter_sdxl/ComfyUI
git clone --depth 1 https://github.com/cubiq/ComfyUI_IPAdapter_plus.git comfyui_ipadapter_sdxl/ComfyUI/custom_nodes/ComfyUI_IPAdapter_plus
git clone https://github.com/kijai/ComfyUI-Florence2.git comfyui_ipadapter_sdxl/ComfyUI/custom_nodes/ComfyUI-Florence2
git -C comfyui_ipadapter_sdxl/ComfyUI/custom_nodes/ComfyUI-Florence2 checkout 9ece3de914214c5f581d725167bc9d0eeb0d1120
ln -s ../../prompt_text_output comfyui_ipadapter_sdxl/ComfyUI/custom_nodes/prompt_text_output
/home/azureuser/code/common-virtual-env/bin/python -m pip install -r comfyui_ipadapter_sdxl/ComfyUI/requirements.txt -r comfyui_ipadapter_sdxl/requirements.txt
/home/azureuser/code/common-virtual-env/bin/python -m pip install -r comfyui_ipadapter_sdxl/ComfyUI/custom_nodes/ComfyUI-Florence2/requirements.txt
mkdir -p comfyui_ipadapter_sdxl/ComfyUI/models/ipadapter
curl -L 'https://huggingface.co/h94/IP-Adapter/resolve/main/sdxl_models/ip-adapter_sdxl_vit-h.safetensors' -o comfyui_ipadapter_sdxl/ComfyUI/models/ipadapter/ip-adapter_sdxl_vit-h.safetensors
curl -L 'https://huggingface.co/h94/IP-Adapter/resolve/main/models/image_encoder/model.safetensors' -o comfyui_ipadapter_sdxl/ComfyUI/models/clip_vision/CLIP-ViT-H-14-laion2B-s32B-b79K.safetensors
```

The existing model must be present at `photomaker-sdxl-video/models/sdxl/`
in Diffusers format, including its UNet, VAE and both text encoders. See
`photomaker-sdxl-video/README.md` for its download instructions and license.
`extra_model_paths.yaml` registers this model without copying it. Review SDXL
and ComfyUI licenses before commercial distribution.

On the first caption request, ComfyUI downloads `microsoft/Florence-2-base`
from Hugging Face into `ComfyUI/models/LLM/Florence-2-base`. This needs network
access and additional disk space; subsequent requests use the local copy. Review
the model's license before use. Captioning uses fp16, so a CUDA GPU is
recommended. Restart ComfyUI after installing the custom nodes.

## Run

Start ComfyUI in one terminal. Do not pass `--disable-all-custom-nodes`:

```bash
/home/azureuser/code/common-virtual-env/bin/python comfyui_ipadapter_sdxl/ComfyUI/main.py --listen 127.0.0.1 --port 8188 --disable-auto-launch --disable-dynamic-vram --disable-cuda-malloc --extra-model-paths-config comfyui_ipadapter_sdxl/extra_model_paths.yaml
```

Start the prompt UI and API in another terminal:

```bash
/home/azureuser/code/common-virtual-env/bin/python comfyui_ipadapter_sdxl/app.py
```

Open **http://127.0.0.1:5005/** for the prompt form or
**http://127.0.0.1:8188/** for ComfyUI's node editor. Both servers are
intended for trusted local use only; neither endpoint provides authentication.
Do not expose them to the internet.

Select a reference image and click **Get prompt from image (Florence-2)** to
replace the prompt with a detailed image caption. Review and edit the result
before generating; it is a model-generated description, not the original
prompt used to create the image. Leave the reference image empty to generate
from the positive and negative prompts without IP-Adapter.

Open **http://127.0.0.1:5005/crop** to crop a PNG, JPEG, or WebP image.
Drag to select a rectangle or enter pixel coordinates, then save it as a new
PNG in the repository-root `image-repository/`. Cropping does not require
ComfyUI and does not overwrite existing images.

## API

`POST /api/caption` accepts multipart form data with a `reference_image` file
(PNG, JPEG, or WebP, up to 16 MB and 40 megapixels) and returns JSON
`{"prompt": "..."}`. It runs a Florence-2 detailed-caption workflow through
ComfyUI, independently of image generation. The request times out after 15
minutes; if the job is still running or ComfyUI becomes unreachable, its
temporary input image is retained under `ComfyUI/input/` and may be removed
manually after the job finishes.

```bash
curl -sS http://127.0.0.1:5005/api/caption -F 'reference_image=@reference.png'
```

`POST /api/crop` accepts multipart form data with `image`, `x`, `y`,
`width`, `height`, and an optional PNG `filename`. Coordinates are in pixels
after applying the image's EXIF orientation. Uploads are limited to 16 MB
and 40 megapixels. The response includes the filename, absolute path, and
local image URL; an existing filename returns 409.

`POST /api/generate` accepts multipart form data, including an optional
`reference_image` file. When supplied, the image is passed through the SDXL
IP-Adapter workflow. The endpoint waits for generation to complete and returns JSON with
the filename, absolute image path, `prompt_path`, seed, ComfyUI prompt ID,
and a local image URL.
For example:

```bash
curl -sS http://127.0.0.1:5005/api/generate \
  -F 'prompt=A sunny forest clearing, colorful storybook 3D animation' \
  -F 'negative_prompt=people, text, watermark' \
  -F 'reference_image=@reference.png' \
  -F 'filename=forest_example.png' \
  -F 'width=1344' -F 'height=768' -F 'steps=30' -F 'cfg=7' -F 'seed=42'
```

Only `prompt` is required. The server chooses a unique filename and random
seed when omitted. `filename` must be a simple `.png` name; a conflict returns
409 if either the PNG or its same-name `.txt` file exists. Dimensions must be multiples of 64 between 512 and 1536, with an area at
most 1536 × 1024. Steps range from 1–100 and CFG from 1–20. A request can take
minutes and times out after 15 minutes; the queued ComfyUI job may continue
after a timeout. ComfyUI may also retain its temporary preview files. If the
API process is killed mid-generation, empty reserved files may need
manual cleanup.

The reference upload is limited to PNG, JPEG, or WebP files up to 16 MB. Its
temporary ComfyUI input copy is removed after generation. Requests without a
reference image continue to use text-to-image generation without IP-Adapter.

Run the API tests with:

```bash
/home/azureuser/code/common-virtual-env/bin/python -m unittest discover -s comfyui_ipadapter_sdxl/tests
```
