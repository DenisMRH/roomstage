#!/usr/bin/env python3
"""Кэширует выровненные пары и обучает только LoRA в SDXL Inpainting с двумя вариантами потерь."""

import argparse
import logging
import math
import random
import time
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np
import torch
from common import MSK, append, lines, now, read, run, save, sha256
from diffusers import (
    DDPMScheduler,
    StableDiffusionXLInpaintPipeline,
    UNet2DConditionModel,
)
from peft import LoraConfig
from safetensors.torch import load_file, save_file
from torch.nn import functional as F

XL = "diffusers/stable-diffusion-xl-1.0-inpainting-0.1"
TARGET = ["attn2.to_q", "attn2.to_k", "attn2.to_v", "attn2.to_out.0"]
CAPTIONS = [
    "a living room furnished with a sofa",
    "a bedroom furnished with a bed",
    "a dining room furnished with a dining table",
    "",
]
SIZE = 768
LAT = SIZE // 8
log = logging.getLogger("adapter")


def install(unet, rank=8):
    unet.requires_grad_(False)
    unet.add_adapter(
        LoraConfig(
            r=rank,
            lora_alpha=rank,
            init_lora_weights="gaussian",
            target_modules=TARGET,
            bias="none",
            lora_dropout=0.0,
        )
    )
    params = {k: v for k, v in unet.named_parameters() if v.requires_grad}
    assert params and all(".lora_" in k and "attn2." in k for k in params)
    assert all(any("." + t + ".lora_A." in k for k in params) for t in TARGET)
    return params


def restore(params, path, alpha=1.0):
    sd = load_file(str(path))
    assert sd.keys() == params.keys()
    with torch.no_grad():
        for k, p in params.items():
            assert sd[k].shape == p.shape
            p.copy_(sd[k] * (alpha if ".lora_B." in k else 1.0))


@torch.inference_mode()
def cache(args, meta):
    m = read(args.data / "_system/manifest.json")
    assert m["status"] == "verified" and m["disjoint"]
    meta.update(
        size=SIZE,
        input_hash=sha256(args.data / "_system/manifest.json"),
        outputs={},
        captions=CAPTIONS,
    )
    pipe = StableDiffusionXLInpaintPipeline.from_pretrained(
        args.weights / XL,
        variant="fp16",
        torch_dtype=torch.float16,
        use_safetensors=True,
        local_files_only=True,
        add_watermarker=False,
    ).to("cuda")
    vae = pipe.vae.float().eval()
    scale = vae.config.scaling_factor
    assert pipe.unet.config.in_channels == 9 and 0 < scale < 1
    emb, _, pooled, _ = pipe.encode_prompt(
        CAPTIONS, device="cuda", do_classifier_free_guidance=False
    )
    meta.update(latent_scale=scale, text_shape=list(emb.shape))
    del pipe
    torch.cuda.empty_cache()
    for part in ["train", "validation"]:
        f = args.data / (part + ".jsonl")
        assert sha256(f) == m["splits"][part]["index"]
        rows = lines(f)
        cache_rows = []
        for left in range(0, len(rows), args.batch):
            xys = []
            ms = []
            ts = []
            for r in rows[left : left + args.batch]:
                folder = args.data / part / r["id"]

                def image(k, folder=folder, r=r):
                    p = folder / (k + ".png")
                    assert sha256(p) == r["sha"][k]
                    return cv2.imread(str(p), -1)

                x, y, mask = image("x"), image("y"), image("rough")
                assert np.all(mask[image("mask_y") > 0] == 255)
                for flip in range(2 if part == "train" else 1):
                    g = cv2.dilate(mask, np.ones((19, 19), np.uint8)) if flip else mask

                    def resize(a, method, flip=flip):
                        return cv2.resize(
                            a[:, ::-1] if flip else a,
                            (SIZE, SIZE),
                            interpolation=method,
                        )

                    a, b = [
                        resize(a, cv2.INTER_CUBIC)[:, :, ::-1].astype("f") / 127.5 - 1
                        for a in (x, y)
                    ]
                    edit = resize(g, cv2.INTER_NEAREST) > 0
                    target = np.where(edit[:, :, None], b, a)
                    xys.extend([target, a * (~edit[:, :, None])])
                    ms.append(edit)
                    ts.append(r["task"])
            px = torch.from_numpy(np.stack(xys)).permute(0, 3, 1, 2).cuda()
            code = vae.encode(px).latent_dist.mode() * scale
            assert torch.isfinite(code).all()
            mask = F.interpolate(
                torch.from_numpy(np.stack(ms)).float()[:, None], (LAT, LAT)
            )
            cache_rows.append(
                (
                    code[::2].half().cpu(),
                    code[1::2].half().cpu(),
                    mask.half(),
                    torch.tensor(ts),
                )
            )
            if left % 128 == 0:
                log.info("%s %d/%d", part, left, len(rows))
        bundle = {
            k: torch.cat(v).contiguous()
            for k, v in zip(["y", "x", "mask", "task"], zip(*cache_rows))
        }
        bundle.update(emb=emb.cpu().contiguous(), pooled=pooled.cpu().contiguous())
        path = args.output_dir / (part + ".safetensors")
        save_file(bundle, str(path))
        meta["outputs"][part] = dict(
            sha256=sha256(path), n=len(bundle["y"]), source=sha256(f)
        )
        log.info("%s %s", part, meta["outputs"][part])


def train(args, meta):
    cfg = read(args.config)
    seed = cfg["seed"]
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    c = read(args.data / "_system/manifest.json")
    assert c["status"] == "verified" and c["size"] == SIZE
    out = args.output_dir
    tmp = out / "_system"

    def fetch(part):
        f = args.data / (part + ".safetensors")
        assert sha256(f) == c["outputs"][part]["sha256"]
        return {k: v.cuda() for k, v in load_file(str(f)).items()}

    tr, va = fetch("train"), fetch("validation")
    base = args.weights / XL
    net = UNet2DConditionModel.from_pretrained(
        base / "unet",
        variant="fp16",
        torch_dtype=torch.bfloat16,
        use_safetensors=True,
        local_files_only=True,
    ).cuda()
    assert net.config.in_channels == 9
    schedule = DDPMScheduler.from_pretrained(base / "scheduler", local_files_only=True)
    assert schedule.config.prediction_type == "epsilon"
    params = install(net, cfg["rank"])
    for p in params.values():
        p.data = p.data.float()
    bs = cfg["batch"]
    accum = cfg["accumulation"]
    n = tr["task"].shape[0] // 2
    assert n % (bs * accum) == 0 and cfg["loss"] in ("global", "area")
    count = n // (bs * accum)
    steps = count * cfg["epochs"]
    meta.update(
        params=cfg,
        trainable=sum(p.numel() for p in params.values()),
        steps=steps,
        data=c["outputs"],
        target=TARGET,
        precision="BF16/FP32 LoRA",
        backend="SDPA",
        prediction="epsilon",
        size=SIZE,
        unet_sha256=sha256(base / "unet/diffusion_pytorch_model.fp16.safetensors"),
    )
    opt = torch.optim.AdamW(
        params.values(), lr=cfg["lr"], weight_decay=0.01, fused=True
    )
    lr = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        cfg["lr"],
        total_steps=steps,
        pct_start=0.08,
        cycle_momentum=False,
        div_factor=10,
        final_div_factor=2,
    )
    ids = torch.tensor(
        [[SIZE, SIZE, 0, 0, SIZE, SIZE]], device="cuda", dtype=torch.bfloat16
    )

    def loss(data, idx, g, aug=False, shift=0):
        clean = data["y"][idx].float()
        x = data["x"][idx.roll(shift)]
        mask = data["mask"][idx]
        tasks = data["task"][idx]
        if aug:
            tasks = torch.where(
                torch.rand(len(idx), device="cuda", generator=g) < 0.06, 3, tasks
            )
        noise = torch.randn(clean.shape, device="cuda", generator=g)
        t = torch.randint(
            schedule.config.num_train_timesteps, (len(idx),), device="cuda", generator=g
        )
        z = schedule.add_noise(clean, noise, t)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = net(
                torch.cat([z, mask, x], 1).bfloat16(),
                t,
                data["emb"][tasks].bfloat16(),
                added_cond_kwargs={
                    "time_ids": ids.expand(len(idx), -1),
                    "text_embeds": data["pooled"][tasks].bfloat16(),
                },
            ).sample.float()
        err = (pred - noise).square().mean(1, keepdim=True)

        def region(w):
            return (
                (err * w).sum((1, 2, 3)) / w.float().sum((1, 2, 3)).clamp_min(1)
            ).mean()

        inner = region(mask)
        outer = region(1 - mask)
        return torch.stack([err.mean(), inner, outer]), pred

    @torch.no_grad()
    def valid():
        net.eval()
        g = torch.Generator(device="cuda").manual_seed(240629)
        totals = []
        for _ in range(2):
            for idx in torch.arange(len(va["task"]), device="cuda").split(bs):
                values, _ = loss(va, idx, g)
                totals.append(values * len(idx))
        outv = (torch.stack(totals).sum(0) / (2 * len(va["task"]))).tolist()
        net.train()
        return dict(zip(["mse", "inside", "outside"], outv))

    g = torch.Generator(device="cuda").manual_seed(seed)

    def probe(shift=0):
        with torch.no_grad():
            return loss(
                va,
                torch.arange(4, device="cuda"),
                torch.Generator(device="cuda").manual_seed(1729),
                shift=shift,
            )[1]

    meta["base"] = valid()
    basepred = probe()
    meta["change_x"] = (basepred - probe(1)).abs().mean().item()
    assert meta["change_x"] > 1e-5
    best = float("inf")
    t0 = time.monotonic()
    step = 0
    log.info("Начато %s, %d шагов, контроль %s", now(), steps, meta["base"])
    save(tmp / "current.json", meta)
    for epoch in range(1, cfg["epochs"] + 1):
        net.train()
        epoch_steps = []
        order = torch.randperm(n, generator=g, device="cuda") * 2 + ((epoch - 1) % 2)
        for chunk in order.split(bs * accum):
            opt.zero_grad(set_to_none=True)
            vals = []
            for idx in chunk.split(bs):
                scores, _ = loss(tr, idx, g, True)
                obj = (
                    scores[0]
                    if cfg["loss"] == "global"
                    else scores[1] + cfg["background"] * scores[2]
                )
                (obj / accum).backward()
                vals.append(scores.detach())
            norm = torch.nn.utils.clip_grad_norm_(
                params.values(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            lr.step()
            step += 1
            losses = torch.stack(vals).mean(0).tolist()
            epoch_steps.append(losses)
            elapsed = time.monotonic() - t0
            rec = dict(
                epoch=epoch,
                step=step,
                loss=losses,
                grad=norm.item(),
                lr=lr.get_last_lr()[0],
                elapsed=elapsed,
            )
            append(tmp / "steps.jsonl", rec)
            if step == 5:
                warm = time.monotonic()
            if step == 10 or step % 32 == 0:
                rate = (step - 5) / (time.monotonic() - warm)
                eta = datetime.now(MSK) + timedelta(
                    seconds=(steps - step) / rate
                    + max(0, cfg["epochs"] - epoch + 1) * 16
                )
                log.info(
                    "Шаг %d/%d %.3f ит/с, ETA %s, %.2f ГиБ, ошибка %.5f",
                    step,
                    steps,
                    rate,
                    eta.isoformat(timespec="seconds"),
                    torch.cuda.max_memory_allocated() / 2**30,
                    losses[1],
                )
            if elapsed > cfg["limit_s"]:
                raise TimeoutError()
        metrics = valid()
        assert all(math.isfinite(v) for v in metrics.values())
        path = out / f"epoch_{epoch}.safetensors"
        save_file(
            {k: v.detach().cpu().contiguous() for k, v in params.items()}, str(path)
        )
        row = dict(
            epoch=epoch,
            step=step,
            train=np.mean(epoch_steps, 0).tolist(),
            time=now(),
            **metrics,
            sha256=sha256(path),
        )
        append(tmp / "epochs.jsonl", row)
        log.info("Эпоха %s", row)
        torch.save(
            dict(
                step=step,
                epoch=epoch,
                optimizer=opt.state_dict(),
                scheduler=lr.state_dict(),
                random=g.get_state(),
                cuda=torch.cuda.get_rng_state(),
                rng=torch.get_rng_state(),
            ),
            tmp / "last.pt",
        )
        if row["inside"] < best:
            best = row["inside"]
            meta["best"] = row
            ref = probe()
        save(tmp / "current.json", meta)
        if epoch - meta["best"]["epoch"] >= cfg["patience"]:
            break
    chosen = out / f"epoch_{meta['best']['epoch']}.safetensors"
    restore(params, chosen)
    replay = probe()
    torch.testing.assert_close(replay, ref, rtol=1e-4, atol=1e-4)
    save_file(
        dict(reference=ref.cpu().contiguous()), str(tmp / "reference.safetensors")
    )
    meta.update(
        peak_gib=torch.cuda.max_memory_allocated() / 2**30,
        steps_done=step,
        train_seconds=time.monotonic() - t0,
        reload_max=float((replay - ref).abs().max()),
        change_base=float((ref - basepred).abs().mean()),
    )
    assert meta["change_base"] > 0


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=["cache", "adapt"])
    cli.add_argument("--output-dir", type=Path, required=True)
    cli.add_argument("--weights", type=Path, required=True)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--config", type=Path)
    cli.add_argument("--batch", type=int, default=3)
    args = cli.parse_args()
    cv2.setNumThreads(1)
    with run(args, __file__, __doc__) as meta:
        assert torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported()
        meta.update(gpu=torch.cuda.get_device_name(), torch=torch.__version__, base=XL)
        if args.action == "cache":
            cache(args, meta)
        else:
            train(args, meta)
