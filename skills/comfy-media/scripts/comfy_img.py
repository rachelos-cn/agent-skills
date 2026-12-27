#!/usr/bin/env python3
"""Submit a text-to-image job to a ComfyUI server (SD1.5 / SDXL), wait, download the image.

Stdlib only. Server address: --host/--port flags, or COMFYUI_HOST / COMFYUI_PORT
environment variables (default 127.0.0.1:8188).

Examples:
  python comfy_img.py "a fox in the snow, photorealistic"                       # SD1.5 512x512
  python comfy_img.py "portrait of a samurai, dramatic lighting" --model sd_xl_base_1.0.safetensors --width 1024 --height 1024 --steps 25 --cfg 6
"""
import argparse
import json
import os
import sys
import time
import urllib.request

DEFAULT_HOST = os.environ.get("COMFYUI_HOST", "127.0.0.1")
DEFAULT_PORT = int(os.environ.get("COMFYUI_PORT", "8188"))
NEGATIVE = ("lowres, bad anatomy, bad hands, text, error, missing fingers, extra digit, "
            "fewer digits, cropped, jpeg artifacts, quality worst, signature, watermark, "
            "username, blurry")


def api(host, port, path, payload=None, timeout=60):
    url = f"http://{host}:{port}{path}"
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data,
                                 headers={"Content-Type": "application/json"} if data else {})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def download(host, port, filename, subfolder, filetype, dest):
    url = f"http://{host}:{port}/view?filename={filename}&subfolder={subfolder}&type={filetype}"
    with urllib.request.urlopen(url, timeout=300) as r, open(dest, "wb") as f:
        f.write(r.read())


def build_workflow(args):
    seed = args.seed if args.seed >= 0 else int.from_bytes(os.urandom(6), "big") % (2**32)
    prefix = f"img_agent/{args.out_prefix}"
    return {
        "ckpt": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": args.model}},
        "pos": {"class_type": "CLIPTextEncode", "inputs": {"text": args.prompt, "clip": ["ckpt", 1]}},
        "neg": {"class_type": "CLIPTextEncode", "inputs": {"text": args.negative, "clip": ["ckpt", 1]}},
        "latent": {"class_type": "EmptyLatentImage",
                   "inputs": {"width": args.width, "height": args.height, "batch_size": 1}},
        "sampler": {"class_type": "KSampler", "inputs": {
            "seed": seed, "steps": args.steps, "cfg": args.cfg,
            "sampler_name": args.sampler, "scheduler": args.scheduler, "denoise": 1.0,
            "model": ["ckpt", 0], "positive": ["pos", 0], "negative": ["neg", 0],
            "latent_image": ["latent", 0]}},
        "decode": {"class_type": "VAEDecode", "inputs": {"samples": ["sampler", 0], "vae": ["ckpt", 2]}},
        "save": {"class_type": "SaveImage", "inputs": {"filename_prefix": prefix, "images": ["decode", 0]}},
    }, seed


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("prompt", help="positive prompt text")
    ap.add_argument("--negative", default=NEGATIVE)
    ap.add_argument("--model", default="v1-5-pruned-emaonly.safetensors",
                    help="checkpoint filename under models/checkpoints (e.g. sd_xl_base_1.0.safetensors)")
    ap.add_argument("--host", default=DEFAULT_HOST)
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--height", type=int, default=512)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--cfg", type=float, default=7.0, help="SD1.5: ~7; SDXL: ~6")
    ap.add_argument("--sampler", default="euler")
    ap.add_argument("--scheduler", default="normal")
    ap.add_argument("--seed", type=int, default=-1, help="-1 = random")
    ap.add_argument("--out", default=".")
    ap.add_argument("--out-prefix", default="gen")
    ap.add_argument("--timeout-min", type=float, default=30.0)
    args = ap.parse_args()

    if args.width % 8 or args.height % 8:
        ap.error("width/height must be multiples of 8 (multiples of 64 recommended)")

    wf, seed = build_workflow(args)
    res = api(args.host, args.port, "/prompt", {"prompt": wf})
    if "error" in res:
        print(json.dumps(res, ensure_ascii=False, indent=2), file=sys.stderr)
        sys.exit(1)
    pid = res["prompt_id"]
    print(f"prompt_id={pid} seed={seed} job submitted", flush=True)

    deadline = time.time() + args.timeout_min * 60
    hist = {}
    while time.time() < deadline:
        time.sleep(3)
        try:
            hist = api(args.host, args.port, f"/history/{pid}")
        except Exception:
            continue
        if pid in hist:
            status = hist[pid].get("status", {})
            if status.get("completed") and status.get("status_str") != "error":
                break
            if status.get("status_str") == "error":
                print(json.dumps(hist[pid], ensure_ascii=False)[:2000], file=sys.stderr)
                sys.exit(1)
    else:
        print(f"timed out after {args.timeout_min} min (job {pid} may still be running)", file=sys.stderr)
        sys.exit(2)

    if not hist[pid]["outputs"]:
        print("note: job hit ComfyUI's node cache (identical inputs + seed); "
              "use a different --seed to force a new image", file=sys.stderr)
        sys.exit(1)

    os.makedirs(args.out, exist_ok=True)
    saved = []
    for node_out in hist[pid]["outputs"].values():
        for v in node_out.get("images", []) + node_out.get("gifs", []):
            dest = os.path.join(args.out, v["filename"])
            download(args.host, args.port, v["filename"], v.get("subfolder", ""),
                     v.get("type", "output"), dest)
            saved.append(dest)
    if not saved:
        print("no image found in job outputs", file=sys.stderr)
        sys.exit(1)
    for p in saved:
        print(f"saved: {p} ({os.path.getsize(p)} bytes)")


if __name__ == "__main__":
    main()