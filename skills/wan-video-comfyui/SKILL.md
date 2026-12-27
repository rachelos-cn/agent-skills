---
name: wan-video-comfyui
description: Generate AI videos (text-to-video and image-to-video, Wan 2.1 model) through a self-hosted ComfyUI server. Use when the user asks to generate, create or render a video/clip/animation from a text prompt or a start image, mentions 生成视频/文生视频/图生视频/视频生成, Wan, or ComfyUI video generation; also use when the user wants to set up such a service (see references/deployment.md).
---

# Wan Video via ComfyUI

## Overview

Submit video-generation jobs to a ComfyUI server running the Wan 2.1 model (T2V/I2V 1.3B).
The bundled script handles the full cycle: build workflow → POST /prompt → poll /history
→ download the MP4 locally. Stdlib-only Python, no dependencies.

Point it at any reachable ComfyUI server with `--host`/`--port` or the `COMFYUI_HOST` /
`COMFYUI_PORT` environment variables (default `127.0.0.1:8188`). If the user has no server
yet, walk them through `references/deployment.md` first (Docker one-shot, ~30 min incl.
model downloads; runs on a 16 GB GPU).

## Quick start

Text-to-video:

```bash
python scripts/comfy_wan.py "a fox running through a snowy forest at dawn, cinematic tracking shot" --out <output-dir>
```

Image-to-video (the script uploads the start image automatically):

```bash
python scripts/comfy_wan.py "the cat starts running toward the camera" --i2v /path/to/cat.png --out <output-dir>
```

On success the script prints `saved: <path> (N bytes)`; hand that MP4 path to the user.

## Choosing parameters

Match cost to the user's intent. On a 16 GB Pascal-class GPU (Tesla P100) the reference
runtimes are:

| Intent | Flags | Approx. runtime (P100) |
|---|---|---|
| Fast preview / draft | `--width 512 --height 512 --length 17 --steps 12` | ~2 min |
| Default (2 s @ 480p) | none (832×480, 33 frames, 20 steps) | ~11 min |
| Longer / smoother clip | `--length 49` or `--length 81` (4n+1 frames) | scales ~linearly with length×steps |

Newer GPUs (Ampere+) are several times faster; keep the same parameter shape.

Constraints enforced by the script: width/height must be multiples of 16; length must be
4n+1. Other flags: `--seed N` (default random), `--cfg 6.0`, `--fps 16`, `--negative TEXT`,
`--timeout-min 40`, `--unet FILENAME` for a different diffusion model installed server-side.

Prompt style: write the positive prompt as one detailed English sentence (subject + action
+ scene + camera motion); the built-in Chinese negative prompt is the Wan standard and
usually needs no override.

## Workflow

1. Confirm the server is reachable: `curl -s -o /dev/null -w '%{http_code}' http://<host>:8188/system_stats` (expect 200).
2. Pick parameters per the table above; for I2V add `--i2v <image>`.
3. Run the script with an explicit `--out` directory inside the workspace; use a long
   command timeout (≥ 15 min for default settings, or run in background).
4. Report the saved MP4 path; present the file to the user when the UI supports it.
5. On failure or timeout, check the queue (`curl -s http://<host>:8188/queue`) — ComfyUI
   runs jobs strictly serially, so a stuck/long job from another session blocks new ones.

## Known pitfalls

- **Node cache**: identical prompt + seed + parameters hit ComfyUI's cache and return
  instantly without generating (script prints a note). Keep the seed random (default) or
  change parameters when a new video is wanted.
- **Serial queue**: one job at a time; concurrent submissions are queued, not parallel.
- **VRAM**: peak ~6.4 GB of 16 GB at default settings on a P100; do not raise resolution
  far beyond 832×480 without lowering length/steps on 16 GB cards.
- **Model must exist server-side**: the script defaults to `wan2.1_t2v_1.3B_bf16.safetensors`
  under `models/diffusion_models/`. A `--unet` value not present on the server fails at
  validation; install models per `references/deployment.md` first.