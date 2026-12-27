# Deploying a ComfyUI + Wan 2.1 video server

A tested recipe for a self-hosted Wan 2.1 text/image-to-video server. Validated end-to-end
on a Tesla P100-PCIE-16GB (Pascal, sm_60) with ComfyUI v0.4.0 + torch 2.5.1+cu124: a
832×480, 33-frame (2 s) generation completes in ~11 min; 512×512/17-frame/12-step in ~2 min.
Peak VRAM ~6.4 GB of 16 GB.

## Requirements

- NVIDIA GPU with ≥ 12 GB VRAM (16 GB comfortable). Pascal (sm_60) works — see version pins below.
- NVIDIA driver supporting CUDA 12.x (e.g. 570.x). Note: CUDA 13 dropped Pascal support,
  so stay on a CUDA 12.x toolchain for older cards.
- ~15 GB disk for models, ~10 GB for the image.
- Docker with the NVIDIA container runtime (`--gpus` support).

## Step 1: Download the models (~9.2 GB)

From the Comfy-Org repackaged repo (fast in mainland China via ModelScope; otherwise
substitute huggingface.co):

```bash
mkdir -p models/{diffusion_models,text_encoders,vae}
B=https://modelscope.cn/models/Comfy-Org/Wan_2.1_ComfyUI_repackaged/resolve/main/split_files
curl -sL -o models/diffusion_models/wan2.1_t2v_1.3B_bf16.safetensors $B/diffusion_models/wan2.1_t2v_1.3B_bf16.safetensors
curl -sL -o models/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors $B/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors
curl -sL -o models/vae/wan_2.1_vae.safetensors $B/vae/wan_2.1_vae.safetensors
```

The fp8 text encoder works on any GPU (ComfyUI dequantizes in software). The 1.3B model
handles both text-to-video and image-to-video.

## Step 2: Build the image

Download the ComfyUI source once (GitHub can be slow in some networks; `codeload.github.com`
directly usually works even when the website does not — note the default branch is `master`):

```bash
curl -sL -o ComfyUI-v0.4.0.tar.gz https://codeload.github.com/comfyanonymous/ComfyUI/tar.gz/refs/tags/v0.4.0
```

Dockerfile (version pins are deliberate — see Pitfalls):

```dockerfile
FROM ubuntu:22.04
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends python3 python3-pip ca-certificates && rm -rf /var/lib/apt/lists/*
COPY ComfyUI-v0.4.0.tar.gz /tmp/
RUN mkdir -p /opt/ComfyUI && tar xzf /tmp/ComfyUI-v0.4.0.tar.gz -C /opt/ComfyUI --strip-components=1 && rm /tmp/ComfyUI-v0.4.0.tar.gz
RUN pip3 install --no-cache-dir --timeout 60 --retries 10 torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1
RUN pip3 install --no-cache-dir --timeout 60 --retries 10 -r /opt/ComfyUI/requirements.txt requests comfyui-workflow-templates==0.7.54
WORKDIR /opt/ComfyUI
EXPOSE 8188
CMD ["python3", "main.py", "--listen", "0.0.0.0", "--port", "8188", "--preview-method", "none"]
```

If you are in mainland China, speed up downloads by adding mirrors:
`-i https://pypi.tuna.tsinghua.edu.cn/simple` on the pip lines and an aliyun apt sources
substitution before `apt-get update` (use `http://`, not `https://` — TLS fails before
ca-certificates is installed).

```bash
docker build -t comfyui-wan:latest .
```

## Step 3: Run

```bash
docker run -d --name comfyui-wan --restart unless-stopped \
  --gpus '"device=0"' \
  -p 8188:8188 \
  -v $(pwd)/models:/opt/ComfyUI/models \
  -v $(pwd)/output:/opt/ComfyUI/output \
  comfyui-wan:latest
```

Verify: `curl -s http://127.0.0.1:8188/system_stats` returns JSON with
`comfyui_version`. Open `http://<host>:8188` for the web UI, or use
`scripts/comfy_wan.py --host <host>` from the agent.

## Pitfalls (all hit and fixed during validation)

1. **ComfyUI master is NOT compatible with torch 2.5.1**: `comfy/quant_ops.py` on master
   registers custom ops with `list[int]` / `X | None` annotations that torch ≤ 2.5's
   `infer_schema` rejects (crash at import). Pin ComfyUI v0.4.0 with torch 2.5.1, or use
   ComfyUI master with torch ≥ 2.6 (check `torch.cuda.get_arch_list()` contains your
   card's sm before upgrading — newer CUDA wheels may drop Pascal).
2. **`requests` is missing from v0.4.0 requirements** but `app/frontend_management.py`
   imports it — add it to the pip install line or the server crash-loops.
3. **`comfyui-workflow-templates`**: v0.4.0 wants 0.7.54; install it explicitly or the UI
   shows a frontend error at startup. Some PyPI mirrors lack newer media-asset packages —
   pin the version that matches your ComfyUI release.
4. **Huge CUDA/cudnn base images are painful to pull** through slow registry mirrors.
   The ubuntu:22.04 base + pip torch works because the torch wheels bundle the CUDA
   runtime libraries; only the driver libs come from the host via the NVIDIA runtime.
5. **GitHub tarballs**: if `github.com` times out, try `codeload.github.com` directly —
   they are served from different infrastructure. The ComfyUI default branch is `master`
   (URLs with `refs/heads/main` return 404).
6. **ComfyUI node cache**: re-submitting an identical workflow + seed returns instantly
   from cache without regenerating. Change the seed for a new video.

## Adding text-to-image models (optional)

The video stack above doubles as an image server. Add SDXL and/or SD1.5 checkpoints
(fast in mainland China via ModelScope, ~45 MB/s):

```bash
mkdir -p models/checkpoints
B=https://modelscope.cn/models
curl -sL -o models/checkpoints/sd_xl_base_1.0.safetensors \
  $B/AI-ModelScope/stable-diffusion-xl-base-1.0/resolve/master/sd_xl_base_1.0.safetensors   # ~6.9 GB
curl -sL -o models/checkpoints/v1-5-pruned-emaonly.safetensors \
  $B/AI-ModelScope/stable-diffusion-v1-5/resolve/master/v1-5-pruned-emaonly.safetensors      # ~4.3 GB
docker restart <container>   # ComfyUI rescans model folders on start
```

Verified on the same P100: SD1.5 512×512 / 20 steps ≈ 20 s; SDXL 1024×1024 / 25 steps /
cfg 6 ≈ 1.5-2 min. Community fine-tunes (realistic/anime SDXL checkpoints, ~6.5 GB each)
drop into the same `models/checkpoints/` directory; on Pascal cards prefer fp16 safetensors
checkpoints and avoid fp8-only files.

## Scaling up (optional)

- 14B models (better quality) need GGUF Q4/Q5 quantizations + ComfyUI block-swap on 16 GB;
  expect several times slower generations.
- For image-to-video with higher start-image fidelity, add the CLIP-Vision model and the
  `WanImageToVideo` node's optional `clip_vision_output` input.