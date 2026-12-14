#!/usr/bin/env python3
"""Меблировка через SDXL и обученный планировщик. На вход нужны только X, задание и seed."""

import argparse
import logging
import math
import os
import re
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from adapter import XL, install, restore
from common import append, digest, lines, read, run, sha256
from diffusers import (
    ControlNetModel,
    DPMSolverMultistepScheduler,
    StableDiffusionXLControlNetInpaintPipeline,
)
from PIL import Image, ImageOps
from placement import Planner, features
from safetensors.torch import load_file
from transformers import (
    AutoImageProcessor,
    AutoModelForDepthEstimation,
    Mask2FormerForUniversalSegmentation,
)

log = logging.getLogger("generate")
DEPTH = "depth-anything/Depth-Anything-V2-Small-hf"
SEG = "facebook/mask2former-swin-base-ade-semantic"
CN = ["diffusers/controlnet-" + m + "-sdxl-1.0-small" for m in ("depth", "canny")]
STYLE = [
    "oatmeal linen",
    "deep teal textured fabric",
    "warm grey woven fabric",
    "cognac leather",
]
PROMPTS = [
    "a living room furnished with a sofa. One full-size three-seat {fabric} sofa against the free wall, upholstered seat cushions, two armrests, a pair of soft throw pillows, natural contact shadows",
    "a bedroom furnished with a bed. Double bed with upholstered headboard against the wall, layered white cotton duvet, plush pillows, linen throw and a wooden nightstand",
    "a dining room furnished with a dining table. A single solid oak dining table and four matching upholstered dining chairs, full view of the tabletop, wooden legs resting on the floor",
]
END = ". Interior photograph, realistic perspective, softly lit, detailed materials, believable scale, shot from the doorway, editorial photography."
NEG = "empty, vacant, plastic, miniature, cartoon, render, plastic blocks, painting, floating, warped, overexposed, cropped, closeup, deformed, people, text, logo"


def seed_for(k, i):
    return int(digest(f"interior-v1|{k}|0|{i}".encode())[:8], 16)


def zone(score, labels, protect):
    h, w = labels.shape
    y, x = np.mgrid[:h, :w]
    ground = (labels == 3).astype("uint8")
    if ground.mean() < 0.024:
        return np.zeros_like(ground)
    prob = cv2.GaussianBlur(
        cv2.resize(score, (w, h), interpolation=cv2.INTER_CUBIC),
        (0, 0),
        0.037 * min(w, h),
    )
    anchor = cv2.dilate(
        ground,
        cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (int(0.23 * w) | 1, int(0.65 * h) | 1)
        ),
    )
    val = prob * (0.22 + 0.78 * anchor)
    val[
        (y < h * 0.27) | (y > h * 0.965) | (x < w * 0.02) | (x > w * 0.98) | protect
    ] = 0
    hot = (val > max(0.035, np.quantile(val, 0.71))).astype("uint8")
    n, cc, _, _ = cv2.connectedComponentsWithStats(hot)
    if n <= 1:
        return hot
    ix = np.argmax(np.bincount(cc.ravel(), weights=val.ravel())[1:]) + 1
    mask = (cc == ix).astype("uint8")

    def ellipse(a, b):
        return cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (int(w * a) | 1, int(h * b) | 1)
        )

    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, ellipse(0.16, 0.12))
    # Оставляем место для спинки над полом.
    up = max(1, round(0.073 * h))
    mask[:-up] = np.maximum(mask[:-up], mask[up:])
    mask = cv2.dilate(mask, ellipse(0.066, 0.07))
    mask[
        protect | (y < h * 0.24) | (y > h * 0.982) | (x < w * 0.009) | (x > w * 0.991)
    ] = 0
    if (mask * ground).mean() < 0.022 or mask.mean() < 0.095:
        mask.fill(0)
    return mask


class Editor:
    def __init__(self, w, planner):
        conf = dict(use_safetensors=True, local_files_only=True)
        self.pre = AutoImageProcessor.from_pretrained(
            w / SEG, use_fast=False, local_files_only=True
        )
        self.seg = (
            Mask2FormerForUniversalSegmentation.from_pretrained(w / SEG, **conf)
            .eval()
            .cuda()
        )
        self.dpre = AutoImageProcessor.from_pretrained(
            w / DEPTH, use_fast=False, local_files_only=True
        )
        self.depth = (
            AutoModelForDepthEstimation.from_pretrained(w / DEPTH, **conf).eval().cuda()
        )
        self.net = Planner().cuda().to(memory_format=torch.channels_last).eval()
        self.net.load_state_dict(load_file(str(planner)))
        params = dict(**conf, variant="fp16", torch_dtype=torch.float16)
        controls = [ControlNetModel.from_pretrained(w / m, **params) for m in CN]
        self.pipe = StableDiffusionXLControlNetInpaintPipeline.from_pretrained(
            w / XL, controlnet=controls, add_watermarker=False, **params
        ).to("cuda")
        assert self.pipe.unet.config.in_channels == 9 and all(
            c.config.in_channels == 4 for c in controls
        )
        self.pipe.scheduler = DPMSolverMultistepScheduler.from_config(
            self.pipe.scheduler.config,
            algorithm_type="dpmsolver++",
            use_karras_sigmas=True,
        )
        self.pipe.set_progress_bar_config(disable=True)
        self.params = install(self.pipe.unet, 8)
        self.pipe.unet.eval()
        self.active = None

    def activate(self, path, alpha):
        ref = (path, alpha)
        if ref == self.active:
            return
        if not path or not alpha:
            self.pipe.unet.disable_adapters()
        else:
            restore(self.params, path, alpha)
            self.pipe.unet.enable_adapters()
        self.active = ref

    def layout(self, im, task):
        rgb = np.array(im)
        h, w = rgb.shape[:2]
        px = self.pre(images=im, return_tensors="pt").pixel_values.cuda()
        seg = (
            self.pre.post_process_semantic_segmentation(
                self.seg(pixel_values=px), target_sizes=[(h, w)]
            )[0]
            .cpu()
            .numpy()
        )
        protect = np.isin(seg, [8, 14, 18, 32, 38, 53, 58, 59, 63, 95, 121, 146])
        protect = cv2.dilate(protect.astype("uint8"), np.ones((5, 5), np.uint8)) > 0
        layout = np.select([seg == 3, seg == 0, protect], [1, 2, 4], default=0).astype(
            "uint8"
        )
        inp = torch.from_numpy(
            cv2.resize(layout, (48, 48), interpolation=cv2.INTER_NEAREST)
        )[None].cuda()
        pred = (
            self.net(features(inp, torch.tensor([task], device="cuda")))
            .sigmoid()[0]
            .cpu()
            .numpy()
        )
        mask = zone(pred[0] * 0.75 + pred[1] * 0.25, seg, protect)
        assert not (mask & protect).any()
        dp = self.dpre(images=im, return_tensors="pt").pixel_values.cuda()
        depth = self.depth(pixel_values=dp).predicted_depth[0].cpu().numpy()
        assert np.isfinite(depth).all() and depth.max() > depth.min()
        depth = cv2.resize(
            cv2.normalize(depth, None, 0, 255, cv2.NORM_MINMAX).astype("uint8"), (w, h)
        )
        edge = cv2.Canny(
            cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (5, 5), 1.1), 30, 85
        )
        return mask, protect, [Image.fromarray(m).convert("RGB") for m in (depth, edge)]

    @torch.inference_mode()
    def generate(self, r, args, modes, paths):
        key = r["id"]
        file = args.data / r["x"]
        assert sha256(file) == r["sha"]
        im = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
        if min(im.size) < 64:
            raise ValueError("Слишком узкое изображение")
        x = np.array(im)
        task = r["task"]
        mask, protect, ctrl = self.layout(im, task)
        w, h = im.size
        scale = min(args.resolution / math.sqrt(w * h), 1536 / max(w, h))
        size = round(w * scale), round(h * scale)
        frame = tuple(math.ceil(a / 64) * 64 for a in size)

        def pad(pic, binary=False):
            pic = pic.resize(
                size, Image.Resampling.NEAREST if binary else Image.Resampling.LANCZOS
            )
            widths = [(0, frame[i] - size[i]) for i in [1, 0]]
            if not binary:
                widths.append((0, 0))
            return Image.fromarray(np.pad(np.array(pic), widths, mode="edge"))

        tmp = args.output_dir / "_system"
        mp = tmp / "masks" / (key + ".png")
        Image.fromarray(mask * 255).save(mp)
        Image.fromarray(protect.astype("uint8") * 255).save(
            tmp / "masks" / (key + "_protected.png")
        )
        dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
        a = np.minimum(dist / max(5, 0.03 * min(im.size)), 1)[:, :, None]
        a = a * a * (3 - 2 * a)
        pic = pad(im)
        control = [pad(p) for p in ctrl]
        edit = pad(Image.fromarray(mask * 255), True)
        seeds = [
            args.seed if args.seed is not None else seed_for(key, j)
            for j in range(args.repeats)
        ]
        prompts = [
            PROMPTS[task].format(fabric=STYLE[s % len(STYLE)]) + END for s in seeds
        ]
        if args.prompt_file:
            prompt = args.prompt_file.read_text(encoding="utf-8").strip()
            if not prompt:
                raise ValueError("Введите описание комнаты.")
            for tokenizer in (self.pipe.tokenizer, self.pipe.tokenizer_2):
                if (
                    len(tokenizer(prompt, truncation=False).input_ids)
                    > tokenizer.model_max_length
                ):
                    raise ValueError("PROMPT_TOO_LONG: сократите описание комнаты")
            prompts = [prompt] * len(seeds)
        negative = NEG + (
            ", ottoman, beanbag, stool, single armchair" if task == 0 else ""
        )
        for name, cfg in modes.items():
            start = time.monotonic()
            self.activate(paths.get(cfg["adapter"]), cfg["alpha"])
            if mask.any():
                n = len(seeds)
                kwargs = dict(
                    prompt=prompts,
                    negative_prompt=[negative] * n,
                    image=[pic] * n,
                    mask_image=[edit] * n,
                    control_image=control,
                    controlnet_conditioning_scale=cfg["control"][:2],
                    control_guidance_start=cfg["control"][2],
                    control_guidance_end=0.96,
                    height=frame[1],
                    width=frame[0],
                    original_size=frame[::-1],
                    target_size=frame[::-1],
                    strength=0.99,
                    num_inference_steps=args.steps,
                    guidance_scale=6.0,
                    generator=[
                        torch.Generator(device="cuda").manual_seed(s) for s in seeds
                    ],
                )
                if "cutoff" in cfg:
                    split_step = cfg["cutoff"]
                    assert 0 < split_step < args.steps - 1 and cfg["adapter"]

                    def switch(pipe, step, t, values, limit=split_step):
                        if step + 1 == limit:
                            pipe.unet.disable_adapters()
                            self.active = None
                        return values

                    kwargs["callback_on_step_end"] = switch
                predictions = self.pipe(**kwargs).images
                if "cutoff" in cfg:
                    assert self.active is None
                assert len(predictions) == n
            else:
                predictions = [None] * len(seeds)
            duration = time.monotonic() - start
            for j, p in enumerate(predictions):
                raw = (
                    im
                    if p is None
                    else p.crop((0, 0, *size)).resize(im.size, Image.Resampling.LANCZOS)
                )
                assert np.array(raw).std() > 3
                z = np.rint(x * (1 - a) + np.array(raw) * a).astype("uint8")
                assert np.array_equal(z[mask == 0], x[mask == 0]) and np.array_equal(
                    z[protect], x[protect]
                )
                dest = args.output_dir / "images" / f"{key}_{j}_{name}.png"
                orig = tmp / "raw" / dest.name
                Image.fromarray(z).save(dest, compress_level=3)
                raw.save(orig, compress_level=2)
                item = dict(
                    id=key,
                    task=task,
                    mode=name,
                    repeat=j,
                    seed=seeds[j],
                    seconds=duration / len(seeds),
                    x_hash=r["sha"],
                    mask_hash=sha256(mp),
                    sha=sha256(dest),
                    raw_hash=sha256(orig),
                    area=float(mask.mean()),
                    path="images/" + dest.name,
                    abstain=int(not mask.any()),
                    frame=frame,
                )
                append(tmp / "records.jsonl", item)


def main(args, meta):
    if os.environ.get("STAGE_SHARED"):
        torch.cuda.set_per_process_memory_fraction(0.53)
    assert torch.cuda.device_count() == 1 and (args.repeats == 1 or args.seed is None)
    torch.manual_seed(3641)
    tmp = args.output_dir / "_system"
    for d in (tmp / "masks", tmp / "raw", args.output_dir / "images"):
        d.mkdir()
    cfg = read(args.config)
    modes = {k: v for k, v in cfg["modes"].items() if not args.modes or k in args.modes}
    assert modes and all(re.fullmatch(r"[A-Za-z0-9_]+", k) for k in modes)
    if args.modes:
        assert set(args.modes) == modes.keys()
    paths = {}
    for c in modes.values():
        if c["adapter"]:
            info = cfg["files"][c["adapter"]]
            path = args.models / info["name"]
            assert sha256(path) == info["sha256"]
            paths[c["adapter"]] = path
    planner = args.models / "planner.safetensors"
    assert sha256(planner) == cfg["planner"]
    if args.image:
        rows = [
            dict(
                id="room",
                task=args.task,
                x=str(args.image.resolve()),
                sha=sha256(args.image),
            )
        ]
        index = rows[0]["sha"]
    else:
        ix = args.data / (args.split + "_x.json")
        rows = read(ix)
        index = sha256(ix)
        assert index == cfg["inputs"][args.split]
        assert all(
            set(r) == {"id", "task", "x", "sha"}
            and re.fullmatch(r"[a-zA-Z0-9_-]+", r["id"])
            and not Path(r["x"]).is_absolute()
            and ".." not in Path(r["x"]).parts
            for r in rows
        )
    rows = rows[: args.limit or None][args.shard :: args.shards]
    assert rows and len({r["id"] for r in rows}) == len(rows)
    meta.update(
        index=index,
        modes=modes,
        config=sha256(args.config),
        device=torch.cuda.get_device_name(),
        precision="fp16",
        backend="SDPA",
        torch=torch.__version__,
        attempts=len(rows) * len(modes) * args.repeats,
    )
    editor = Editor(args.weights, planner)
    t = time.monotonic()
    for i, r in enumerate(rows, 1):
        editor.generate(r, args, modes, paths)
        sec = (time.monotonic() - t) / i
        log.info(
            "%d/%d комнат, %.2f с на комнату, осталось %.0f с",
            i,
            len(rows),
            sec,
            sec * (len(rows) - i),
        )
    listing = lines(tmp / "records.jsonl")
    assert len(listing) == meta["attempts"] == len({i["path"] for i in listing})
    for j in listing:
        assert sha256(args.output_dir / j["path"]) == j["sha"]
    meta.update(
        records=sha256(tmp / "records.jsonl"),
        peak_gib=torch.cuda.max_memory_allocated() / 2**30,
        abstains=sum(i["abstain"] for i in listing),
        seconds=time.monotonic() - t,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--data", type=Path, default=Path("data/rgb"))
    p.add_argument("--weights", type=Path, default=Path("weights"))
    p.add_argument("--models", type=Path, default=Path("models"))
    p.add_argument("--config", type=Path, default=Path("config/final.json"))
    p.add_argument("--modes", nargs="+")
    p.add_argument("--image", type=Path)
    p.add_argument(
        "--prompt-file", type=Path, help="Описание комнаты в UTF-8 для --image"
    )
    p.add_argument("--task", type=int, choices=range(3), default=0)
    p.add_argument("--seed", type=int)
    p.add_argument("--limit", type=int)
    p.add_argument("--split", default="validation")
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--resolution", type=int, default=1024)
    p.add_argument("--steps", type=int, default=26)
    p.add_argument("--repeats", type=int, default=1)
    args = p.parse_args()
    if args.prompt_file and not args.image:
        p.error("--prompt-file требует --image")
    cv2.setNumThreads(1)
    with run(args, __file__, __doc__) as meta:
        main(args, meta)
