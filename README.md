# agent-skills

A collection of agent skills. Install any skill with the Vercel Skills CLI:

```bash
npx skills add rachelos-cn/agent-skills@wan-video-comfyui
```

## Skills

### wan-video-comfyui

Generate AI videos (text-to-video and image-to-video, Wan 2.1) through a self-hosted
ComfyUI server. The bundled `scripts/comfy_wan.py` (stdlib-only Python) submits a job,
polls for completion and downloads the MP4. Point it at any ComfyUI server with
`--host`/`--port` or the `COMFYUI_HOST`/`COMFYUI_PORT` environment variables.

- `skills/wan-video-comfyui/SKILL.md` — agent instructions, parameter guidance, pitfalls
- `skills/wan-video-comfyui/scripts/comfy_wan.py` — the job runner
- `skills/wan-video-comfyui/references/deployment.md` — tested end-to-end recipe to deploy
  your own server (Docker, model downloads, GPU notes incl. Pascal/sm_60, all pitfalls hit
  during validation)

Validated on: Tesla P100-PCIE-16GB, ComfyUI v0.4.0, torch 2.5.1+cu124 — 832×480 / 33-frame
(2 s) generation in ~11 min; 512×512 / 17-frame / 12-step in ~2 min.