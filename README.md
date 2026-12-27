# agent-skills

A collection of agent skills. Install any skill with the Vercel Skills CLI:

```bash
npx skills add rachelos-cn/agent-skills@comfy-media
```

## Skills

### comfy-media

Generate AI images and videos through a self-hosted ComfyUI server:

- `scripts/comfy_img.py` — text-to-image (SD 1.5 default, SDXL for quality)
- `scripts/comfy_wan.py` — text-to-video and image-to-video (Wan 2.1)

Both are stdlib-only Python: submit a job, poll for completion, download the file. Point
them at any ComfyUI server with `--host`/`--port` or the `COMFYUI_HOST`/`COMFYUI_PORT`
environment variables.

- `skills/comfy-media/SKILL.md` — agent instructions, parameter guidance, pitfalls
- `skills/comfy-media/scripts/` — the two job runners
- `skills/comfy-media/references/deployment.md` — tested end-to-end recipe to deploy your
  own server (Docker, model downloads for video + image models, GPU notes incl.
  Pascal/sm_60, all pitfalls hit during validation)

Validated on: Tesla P100-PCIE-16GB, ComfyUI v0.4.0, torch 2.5.1+cu124 —
SD1.5 512×512 / 20 steps ≈ 20 s; SDXL 1024×1024 / 25 steps ≈ 1.5-2 min;
Wan 2.1 video 832×480 / 33 frames (2 s) ≈ 11 min, 512×512 / 17 frames / 12 steps ≈ 2 min.