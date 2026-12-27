---
name: comfy-media
description: Generate AI images and videos through a self-hosted ComfyUI server (SD 1.5 / SDXL text-to-image; Wan 2.1 text-to-video and image-to-video). Use when the user asks to generate, draw, create or render an image/picture/poster/avatar or a video/clip/animation from a text prompt or a start image, mentions 生成图片/画一张/文生图/生成视频/文生视频/图生视频, Wan, SDXL, or ComfyUI media generation; also use when the user wants to set up such a service (see references/deployment.md).
---

# Comfy Media (images + video)

## Overview

Submit generation jobs to a ComfyUI server. Two bundled scripts, both stdlib-only Python,
handle the full cycle: build workflow → POST /prompt → poll /history → download the file
locally:

- `scripts/comfy_img.py` — text-to-image (SD 1.5 default, SDXL for quality)
- `scripts/comfy_wan.py` — text-to-video and image-to-video (Wan 2.1 1.3B)

Point them at any reachable ComfyUI server with `--host`/`--port` or the `COMFYUI_HOST` /
`COMFYUI_PORT` environment variables (default `127.0.0.1:8188`). If the user has no server
yet, walk them through `references/deployment.md` first (Docker one-shot, ~30 min incl.
model downloads; runs on a 16 GB GPU).

## Quick start

Image (SD1.5, ~20 s at 512×512 on a P100):

```bash
python scripts/comfy_img.py "a red fox sitting in fresh snow, soft morning light, photorealistic" --out <output-dir>
```

Image (SDXL, quality workhorse; ~1.5-2 min at 1024×1024 on a P100):

```bash
python scripts/comfy_img.py "portrait of a samurai, dramatic lighting" --model sd_xl_base_1.0.safetensors --width 1024 --height 1024 --steps 25 --cfg 6 --out <output-dir>
```

Video (text-to-video, ~11 min for 2 s @ 480p on a P100):

```bash
python scripts/comfy_wan.py "a fox running through a snowy forest at dawn, cinematic tracking shot" --out <output-dir>
```

Image-to-video (the script uploads the start image automatically):

```bash
python scripts/comfy_wan.py "the cat starts running toward the camera" --i2v /path/to/cat.png --out <output-dir>
```

On success each script prints `saved: <path> (N bytes)`; hand that file path to the user.

## Choosing parameters

Match cost to the user's intent. Reference runtimes on a 16 GB Pascal-class GPU (Tesla P100):

| Task | Flags | Approx. runtime (P100) |
|---|---|---|
| Image draft | SD1.5 default (512×512, 20 steps) | ~20 s |
| Image quality | SDXL `--model sd_xl_base_1.0.safetensors --width 1024 --height 1024 --steps 25 --cfg 6` | ~1.5-2 min |
| Video preview | `--width 512 --height 512 --length 17 --steps 12` | ~2 min |
| Video default (2 s @ 480p) | none (832×480, 33 frames, 20 steps) | ~11 min |
| Longer video | `--length 49` or `--length 81` (4n+1 frames) | scales ~linearly |

Newer GPUs (Ampere+) are several times faster; keep the same parameter shape.

Image constraints: width/height multiples of 8 (use 64-multiples); SD1.5 likes ~7 CFG,
SDXL likes ~6 CFG. Video constraints: width/height multiples of 16, length 4n+1.
Shared flags: `--seed N` (default random), `--negative TEXT`, `--timeout-min`,
`--host/--port`; video also `--unet FILENAME` and `--fps`.

Prompt style: one detailed English sentence (subject + action/style + scene + lighting or
camera motion); the video script's built-in Chinese negative prompt is the Wan standard.

## Workflow

1. Confirm the server is reachable: `curl -s -o /dev/null -w '%{http_code}' http://<host>:8188/system_stats` (expect 200).
2. Pick the script and parameters per the table above; for I2V add `--i2v <image>`.
3. Run with an explicit `--out` directory inside the workspace; images need a short
   timeout, videos ≥ 15 min (default settings) — run video jobs in background.
4. Report the saved file path; present the file to the user when the UI supports it.
5. On failure or timeout, check the queue (`curl -s http://<host>:8188/queue`) — ComfyUI
   runs jobs strictly serially, so a stuck/long job from another session blocks new ones.

## Known pitfalls

- **Node cache**: identical prompt + seed + parameters hit ComfyUI's cache and return
  instantly without generating (script prints a note). Keep the seed random (default) or
  change parameters when a new result is wanted.
- **Serial queue**: one job at a time; concurrent submissions are queued, not parallel.
- **VRAM**: video peaks ~6.4 GB of 16 GB at default settings; SDXL 1024² fits comfortably.
  Do not raise video resolution far beyond 832×480 without lowering length/steps on 16 GB
  cards.
- **Model must exist server-side**: a `--model`/`--unet` value not present on the server
  fails at validation. Install models per `references/deployment.md` first (checkpoints
  under `models/checkpoints/`, video models under `models/diffusion_models/`).
- **FLUX / SD3.5-class models are not recommended on Pascal cards** (no FP8/BF16
  acceleration; generations would take many minutes to hours).