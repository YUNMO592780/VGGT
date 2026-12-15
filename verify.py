import argparse
import json
import sys
import time
from pathlib import Path
from importlib import metadata

import cv2
import psutil
import torch
import torchvision
from einops import rearrange

root = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("--images", type=Path)
parser.add_argument("--max-frames", type=int, choices=[2,4,6,8], default=2)
parser.add_argument("--size", type=int, choices=[280,336,392,518], default=336)
parser.add_argument("--preflight", action="store_true")
args = parser.parse_args()
if args.preflight and not args.images:
    parser.error("--preflight requires --images")
torch.cuda.set_per_process_memory_fraction(0.80)
dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
info = dict(python=sys.version, gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda,
            precision=str(dtype), tests=[])
for name in ["torch","torchvision","opencv-python","numpy","einops","huggingface-hub","open3d","pillow","safetensors"]:
    try:
        info[name] = metadata.version(name)
    except metadata.PackageNotFoundError:
        info[name] = None
out = root / "outputs"
out.mkdir(exist_ok=True)
mode = "gpu_check"
def prepare(paths):
    images = load_and_preprocess_images(paths)
    h, w = images.shape[-2:]
    size = [max(14, round(dim * args.size / max(h,w) / 14)*14) for dim in (h,w)]
    return torch.nn.functional.interpolate(images, size=size, mode="bilinear", align_corners=False, antialias=True)

if args.images:
    mode = "vggt"
    repo = root / "third_party/vggt"
    sys.path.insert(0, str(repo))
    from vggt.models.vggt import VGGT
    from vggt.utils.load_fn import load_and_preprocess_images
    from huggingface_hub import snapshot_download
    paths = sorted(str(p) for p in args.images.iterdir() if p.suffix.lower() in {".jpg",".jpeg",".png"})
    if len(paths)<2:
        parser.error("Need at least two overlapping images")
    info.update(size=args.size, max_frames=args.max_frames, allocator_fraction=0.8,
                available_ram_GiB=psutil.virtual_memory().available/2**30,
                free_gpu_GiB=torch.cuda.mem_get_info()[0]/2**30)
    print(info, flush=True)
    if args.preflight:
        for n in range(2,min(args.max_frames,len(paths))+1,2):
            batch = prepare(paths[:n]).cuda()
            assert torch.isfinite(batch).all()
            print("Preprocessing only:", tuple(batch.shape))
        sys.exit(0)
    if info["available_ram_GiB"] < 6 or info["free_gpu_GiB"] < 6:
        sys.exit("Low memory: free at least 6 GiB each of system RAM and VRAM before loading VGGT.")
    snapshot = snapshot_download("facebook/VGGT-1B", allow_patterns=["config.json","model.safetensors"], cache_dir=root/"checkpoints")
    info["revision"] = Path(snapshot).name
    model = VGGT.from_pretrained(snapshot).eval()
    model.track_head = None
    model.aggregator.to(dtype=dtype)
    model.cuda()
else:
    model = torch.nn.Conv2d(3,64,14,stride=14).cuda().eval()
    paths = []
info["mode"] = mode
@torch.inference_mode()
def run(n):
    images = prepare(paths[:n]) if args.images else torch.rand(n,3,args.size,args.size)
    x = images.cuda()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.autocast("cuda",dtype=dtype):
        if args.images:
            pred = model(x)
        else:
            tokens = rearrange(model(x),"n c h w -> 1 1 (n h w) c")
            pred = {"synthetic_attention":torch.nn.functional.scaled_dot_product_attention(tokens,tokens,tokens)}
    torch.cuda.synchronize()
    row = dict(frames=n,seconds=time.perf_counter()-start,peak_MiB=torch.cuda.max_memory_allocated()/2**20)
    row["reserved_MiB"] = torch.cuda.max_memory_reserved()/2**20
    tensors = {k:v.cpu() for k,v in pred.items() if torch.is_tensor(v)}
    row["shapes"] = {k:list(v.shape) for k,v in tensors.items()}
    if not all(torch.isfinite(v).all().item() for v in tensors.values()):
        raise ValueError("Nonfinite output")
    if args.images and n==2:
        torch.save({k:v.cpu() for k,v in tensors.items()},out/"two_views.pt")
    return row

for n in range(2,args.max_frames+1,2):
    if args.images and len(paths)<n:
        break
    try:
        row = run(n)
    except torch.cuda.OutOfMemoryError:
        row = dict(frames=n,error="OOM")
    info["tests"].append(row)
    (out/(mode+".json")).write_text(json.dumps(info,indent=2),encoding="utf8")
    print(row)
    torch.cuda.empty_cache()
    if "error" in row or row["reserved_MiB"] >= 5800:
        print("Stopped before increasing frame count")
        break
