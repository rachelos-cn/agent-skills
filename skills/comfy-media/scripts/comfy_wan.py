#!/usr/bin/env python3
"""Submit a Wan 2.1 video job to a ComfyUI server, wait, and download the MP4.

Stdlib only. Works for text-to-video (default) and image-to-video (--i2v IMAGE).
Server address: --host/--port flags, or COMFYUI_HOST / COMFYUI_PORT environment
variables (default 127.0.0.1:8188). To set up such a server, see
references/deployment.md.

Examples:
  python comfy_wan.py "a fox running through a snowy forest, tracking camera"
  python comfy_wan.py "a cat surfing" --i2v cat.png --length 49 --steps 25
  python comfy_wan.py "timelapse of clouds" --width 512 --height 512 --length 17 --steps 12
"""
import argparse
import io
import json
import mimetypes
import os
import sys
import time
import urllib.request
import uuid

DEFAULT_HOST = os.environ.get("COMFYUI_HOST", "127.0.0.1")
DEFAULT_PORT = int(os.environ.get("COMFYUI_PORT", "8188"))
UNET = "wan2.1_t2v_1.3B_bf16.safetensors"
CLIP = "umt5_xxl_fp8_e4m3fn_scaled.safetensors"
VAE = "wan_2.1_vae.safetensors"
NEGATIVE = ("色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，"
            "最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，"
            "画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，"
            "杂乱的背景，三条腿，背景人很多，倒着走")


def api(host, port, path, payload=None, timeout=60):
    url = f"http://{host}:{port}{path}"
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data,
                                 headers={"Content-Type": "application/json"} if data else {})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def upload_image(host, port, path):
    """POST /upload/image (multipart), return (name, subfolder)."""
    boundary = uuid.uuid4().hex
    filename = os.path.basename(path)
    ctype = mimetypes.guess_type(filename)[0] or "application/octet-stream"
    with open(path, "rb") as f:
        content = f.read()
    body = (f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="image"; filename="{filename}"\r\n'
            f"Content-Type: {ctype}\r\n\r\n").encode() + content + \
           f"\r\n--{boundary}--\r\n".encode()
    req = urllib.request.Request(f"http://{host}:{port}/upload/image", data=body,
                                 headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    with urllib.request.urlopen(req, timeout=120) as r:
        d = json.load(r)
    return d["name"], d.get("subfolder", "")


def download_output(host, port, filename, subfolder, filetype, dest):
    url = f"http://{host}:{port}/view?filename={filename}&subfolder={subfolder}&type={filetype}"
    with urllib.request.urlopen(url, timeout=300) as r, open(dest, "wb") as f:
        f.write(r.read())


def build_workflow(args, image_ref=None):
    seed = args.seed if args.seed >= 0 else int.from_bytes(os.urandom(6), "big") % (2**32)
    prefix = f"wan_agent/{args.out_prefix}"
    wf = {
        "unet": {"class_type": "UNETLoader",
                 "inputs": {"unet_name": args.unet, "weight_dtype": "default"}},
        "clip": {"class_type": "CLIPLoader",
                 "inputs": {"clip_name": CLIP, "type": "wan", "device": "default"}},
        "vae": {"class_type": "VAELoader", "inputs": {"vae_name": VAE}},
        "pos": {"class_type": "CLIPTextEncode", "inputs": {"text": args.prompt, "clip": ["clip", 0]}},
        "neg": {"class_type": "CLIPTextEncode", "inputs": {"text": args.negative, "clip": ["clip", 0]}},
        "shift": {"class_type": "ModelSamplingSD3", "inputs": {"shift": 8.0, "model": ["unet", 0]}},
        "sampler": {"class_type": "KSampler", "inputs": {
            "seed": seed, "steps": args.steps, "cfg": args.cfg,
            "sampler_name": "uni_pc", "scheduler": "simple", "denoise": 1.0,
            "model": ["shift", 0], "positive": ["pos", 0], "negative": ["neg", 0],
            "latent_image": ["latent", 0]}},
        "decode": {"class_type": "VAEDecode", "inputs": {"samples": ["sampler", 0], "vae": ["vae", 0]}},
        "video": {"class_type": "CreateVideo", "inputs": {"fps": args.fps, "images": ["decode", 0]}},
        "save": {"class_type": "SaveVideo", "inputs": {
            "filename_prefix": prefix, "format": "auto", "codec": "auto", "video": ["video", 0]}},
    }
    if image_ref is None:  # text-to-video
        wf["latent"] = {"class_type": "EmptyHunyuanLatentVideo", "inputs": {
            "width": args.width, "height": args.height, "length": args.length, "batch_size": 1}}
    else:  # image-to-video
        name, subfolder = image_ref
        wf["load_image"] = {"class_type": "LoadImage", "inputs": {
            "image": name, "upload": "image"}}
        wf["latent"] = {"class_type": "WanImageToVideo", "inputs": {
            "positive": ["pos", 0], "negative": ["neg", 0], "vae": ["vae", 0],
            "width": args.width, "height": args.height, "length": args.length,
            "batch_size": 1, "start_image": ["load_image", 0]}}
    return wf, seed


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("prompt", help="positive prompt text")
    ap.add_argument("--i2v", metavar="IMAGE", help="start image for image-to-video")
    ap.add_argument("--negative", default=NEGATIVE, help="negative prompt (default: Wan standard)")
    ap.add_argument("--host", default=DEFAULT_HOST)
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--unet", default=UNET, help="diffusion model filename under models/diffusion_models")
    ap.add_argument("--width", type=int, default=832, help="multiple of 16")
    ap.add_argument("--height", type=int, default=480, help="multiple of 16")
    ap.add_argument("--length", type=int, default=33, help="frames, must be 4n+1 (33=~2s @16fps)")
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--cfg", type=float, default=6.0)
    ap.add_argument("--fps", type=int, default=16)
    ap.add_argument("--seed", type=int, default=-1, help="-1 = random")
    ap.add_argument("--out", default=".", help="directory to save the MP4 into")
    ap.add_argument("--out-prefix", default="gen", help="output filename prefix")
    ap.add_argument("--timeout-min", type=float, default=40.0)
    args = ap.parse_args()

    if args.width % 16 or args.height % 16:
        ap.error("width/height must be multiples of 16")
    if (args.length - 1) % 4:
        ap.error("length must be 4n+1 (e.g. 17, 33, 49, 81)")

    image_ref = upload_image(args.host, args.port, args.i2v) if args.i2v else None
    wf, seed = build_workflow(args, image_ref)
    res = api(args.host, args.port, "/prompt", {"prompt": wf})
    if "error" in res:
        print(json.dumps(res, ensure_ascii=False, indent=2), file=sys.stderr)
        sys.exit(1)
    pid = res["prompt_id"]
    print(f"prompt_id={pid} seed={seed} job submitted", flush=True)

    deadline = time.time() + args.timeout_min * 60
    while time.time() < deadline:
        time.sleep(5)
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

    os.makedirs(args.out, exist_ok=True)
    saved = []
    for node_out in hist[pid]["outputs"].values():
        files = (node_out.get("videos", []) + node_out.get("gifs", []) +
                 [v for v in node_out.get("images", [])
                  if os.path.splitext(v.get("filename", ""))[1].lower() in (".mp4", ".webm", ".gif", ".webp")])
        for v in files:
            dest = os.path.join(args.out, v["filename"])
            download_output(args.host, args.port, v["filename"], v.get("subfolder", ""), v.get("type", "output"), dest)
            saved.append(dest)
    if not saved:
        if not hist[pid]["outputs"]:
            print("note: job hit ComfyUI's node cache (identical inputs + seed) — nothing was "
                  "re-generated; use a different --seed or change parameters to force a new run",
                  file=sys.stderr)
        print("no video found in job outputs", file=sys.stderr)
        sys.exit(1)
    for p in saved:
        print(f"saved: {p} ({os.path.getsize(p)} bytes)")


if __name__ == "__main__":
    main()