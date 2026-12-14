#!/usr/bin/env python3
"""Обучает пространственный планировщик меблировки и проверяет перенос весов."""

import argparse
import json
import logging
import math
import os
import random
import time
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np
import torch
from common import MSK, git_commit, setup_system_dir, sha256, write_manifest
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F

DATA = Path("data/front_plans_v2")
DEVICE = "cuda"
WARP = False
log = logging.getLogger("planner")


def now():
    return datetime.now(MSK).isoformat(timespec="seconds")


def block(i, o):
    return nn.Sequential(
        nn.Conv2d(i, o, 3, padding=1, bias=False),
        nn.GroupNorm(8, o),
        nn.SiLU(),
        nn.Conv2d(o, o, 3, padding=1, bias=False),
        nn.GroupNorm(8, o),
        nn.SiLU(),
    )


class Planner(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = block(8, 24)
        self.b = block(24, 48)
        self.c = block(48, 64)
        self.d = block(64, 96)
        self.up = block(160, 64)
        self.out = nn.Sequential(block(112, 32), nn.Conv2d(32, 2, 1))

    def forward(self, x):
        a = self.a(x)
        b = self.b(F.avg_pool2d(a, 2))
        c = self.c(F.avg_pool2d(b, 2))
        d = self.d(F.avg_pool2d(c, 2))
        e = self.up(torch.cat([c, F.interpolate(d, scale_factor=2)], 1))
        return F.interpolate(
            self.out(torch.cat([b, F.interpolate(e, scale_factor=2)], 1)).float(),
            scale_factor=2,
            mode="bilinear",
            align_corners=False,
        )


def features(layout, task, augment=False):
    maps = torch.stack(
        [layout == 1, layout == 2, (layout == 4) | (layout == 5)], 1
    ).float()
    if augment:
        keep = torch.rand(len(layout), 3, 1, 1, device=layout.device)
        maps[:, 1:] *= keep[:, 1:] > 0.18
        maps = torch.where(keep < 0.2, F.max_pool2d(maps, 5, 1, 2), maps)
        maps = torch.where(keep > 0.8, -F.max_pool2d(-maps, 5, 1, 2), maps)
    y, x = torch.meshgrid(
        *[torch.linspace(-1, 1, 48, device=layout.device)] * 2, indexing="ij"
    )
    return torch.cat(
        [
            maps,
            (task[:, None] == torch.arange(3, device=layout.device)[None])
            .float()[:, :, None, None]
            .expand(-1, -1, 48, 48),
            torch.stack([x, y])[None].expand(len(layout), 2, 48, 48),
        ],
        1,
    ).contiguous(memory_format=torch.channels_last)


def dataset(split, checked):
    path = DATA / (split + ".jsonl")
    assert sha256(path) == checked[split]["sha256"]
    rows = [json.loads(s) for s in path.read_bytes().splitlines()]
    assert len(rows) == checked[split]["count"]
    data = np.empty((len(rows), 48, 48, 3), np.uint8)
    for i, r in enumerate(rows):
        f = DATA / r["file"]
        assert sha256(f) == r["sha256"]
        data[i] = cv2.imread(str(f), -1)[1::2, 1::2]
    return torch.from_numpy(data).cuda(), torch.tensor(
        [r["task"] for r in rows], device=DEVICE
    )


def batch(data, idx, aug):
    arr, tasks = data
    mat = arr[idx].permute(0, 3, 1, 2)
    if aug and WARP:
        theta = torch.zeros(len(idx), 2, 3, device=DEVICE)
        theta[:, 0, 0] = torch.empty(len(idx), device=DEVICE).uniform_(0.84, 1.08)
        theta[:, 1, 1] = torch.empty(len(idx), device=DEVICE).uniform_(0.86, 1.06)
        theta[:, :, 2].uniform_(-0.105, 0.105)
        grid = F.affine_grid(theta, mat.size(), align_corners=False)
        mat = F.grid_sample(
            mat.float(),
            grid,
            mode="nearest",
            padding_mode="border",
            align_corners=False,
        )
    if aug:
        mat = torch.where(
            torch.rand(len(idx), 1, 1, 1, device=DEVICE) > 0.5, mat, mat.flip(-1)
        )
    return features(mat[:, 0], tasks[idx], aug), mat[:, 1:].float()


@torch.no_grad()
def evaluate(net, data, prior):
    net.eval()
    stats = []
    for idx in torch.arange(len(data[0]), device=DEVICE).split(128):
        x, y = batch(data, idx, False)
        pred = net(x).sigmoid()
        naive = prior[data[1][idx]]

        def measure(p, y=y):
            # Обоим методам разрешена четверть кадра, размер цели неизвестен.
            score = (p[:, 0] * 0.75 + p[:, 1] * 0.25).flatten(1)
            sel = torch.zeros_like(score).scatter_(1, score.topk(576, 1).indices, 1.0)
            true = y[:, 0].flatten(1)
            hit = (true * sel).sum(1)
            return torch.stack(
                [
                    hit / (true.sum(1) + 576 - hit),
                    hit / true.sum(1),
                    ((p - y) ** 2).mean((1, 2, 3)),
                ],
                1,
            )

        stats.append(torch.cat([measure(pred), measure(naive)], 1))
    return dict(
        zip(
            ["iou", "recall", "brier", "prior_iou", "prior_recall", "prior_brier"],
            torch.cat(stats).mean(0).tolist(),
        )
    )


def learn(out, tmp, meta):
    start = time.monotonic()
    cfg = meta["params"]
    checks = meta["data"]
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    random.seed(cfg["seed"])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    train = dataset("train", checks)
    val = dataset("validation", checks)
    prior = torch.stack(
        [
            train[0][train[1] == i, :, :, 1:].float().mean(0).permute(2, 0, 1)
            for i in range(3)
        ]
    )
    prior = (prior + prior.flip(-1)) * 0.5
    save_file({"prior": prior.contiguous().cpu()}, str(out / "prior.safetensors"))
    net = Planner().cuda().to(memory_format=torch.channels_last)
    meta["parameters"] = sum(p.numel() for p in net.parameters())
    bs = cfg["batch"]
    n = len(train[0])
    steps = math.ceil(n / bs) * cfg["epochs"]
    optim = torch.optim.AdamW(
        net.parameters(), lr=cfg["lr"], weight_decay=0.01, fused=True
    )
    sched = torch.optim.lr_scheduler.OneCycleLR(
        optim, cfg["lr"], total_steps=steps, pct_start=0.09, cycle_momentum=False
    )
    ckpt = tmp / "epochs"
    ckpt.mkdir()
    step = 0
    best = -1
    hw = meta["device"]
    log.info(
        "Старт %s, %d шагов, %d параметров, %s", now(), steps, meta["parameters"], hw
    )
    torch.cuda.synchronize()
    t0 = time.monotonic()
    meta.update(training_started=now(), steps=steps)
    write_manifest(tmp, **meta)
    for epoch in range(1, cfg["epochs"] + 1):
        net.train()
        losses = []
        for idx in torch.randperm(n, device=DEVICE).split(bs):
            optim.zero_grad(set_to_none=True)
            x, y = batch(train, idx, True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = net(x)
            p = logits.sigmoid()
            dice = (
                1 - ((2 * (p * y).sum((2, 3)) + 1) / ((p + y).sum((2, 3)) + 1)).mean()
            )
            loss = F.binary_cross_entropy_with_logits(logits, y) + 0.30 * dice
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            optim.step()
            sched.step()
            step += 1
            losses.append(loss.detach())
            if step == 20 or step % 100 == 0:
                torch.cuda.synchronize()
                if step == 20:
                    warm = time.monotonic()
                else:
                    rate = (step - 20) / (time.monotonic() - warm)
                    eta = datetime.now(MSK) + timedelta(
                        seconds=(steps - step) / rate
                        + max(0, cfg["epochs"] - epoch + 1) * 0.25
                    )
                    log.info(
                        "Шаг %d/%d, %.2f ит/с, ETA %s, loss %.4f",
                        step,
                        steps,
                        rate,
                        eta.isoformat(timespec="seconds"),
                        loss.item(),
                    )
                    with (tmp / "speed.jsonl").open("a") as stream:
                        print(
                            json.dumps(
                                dict(
                                    at=now(),
                                    step=step,
                                    steps=steps,
                                    rate=rate,
                                    eta=eta.isoformat(timespec="seconds"),
                                )
                            ),
                            file=stream,
                        )
            if time.monotonic() - start > cfg["deadline_s"]:
                raise TimeoutError()
        metrics = evaluate(net, val, prior)
        path = ckpt / f"{epoch}.safetensors"
        save_file(
            {k: v.detach().cpu().contiguous() for k, v in net.state_dict().items()},
            str(path),
        )
        row = dict(
            epoch=epoch,
            step=step,
            **metrics,
            loss=torch.stack(losses).mean().item(),
            at=now(),
            sha256=sha256(path),
        )
        with (tmp / "epochs.jsonl").open("a") as stream:
            print(json.dumps(row), file=stream)
        log.info("Эпоха %s", row)
        if row["iou"] > best:
            best = row["iou"]
            meta["best"] = row
            ref = (
                net(batch(val, torch.arange(8, device=DEVICE), False)[0])
                .detach()
                .clone()
            )
    assert step == steps
    os.link(ckpt / f"{meta['best']['epoch']}.safetensors", out / "planner.safetensors")
    net = Planner().cuda().to(memory_format=torch.channels_last).eval()
    net.load_state_dict(load_file(str(out / "planner.safetensors")))
    with torch.no_grad():
        replay = net(batch(val, torch.arange(8, device=DEVICE), False)[0])
    torch.testing.assert_close(ref, replay, rtol=1e-5, atol=1e-5)
    meta.update(
        steps_elapsed_s=time.monotonic() - t0,
        train_finished=now(),
        reload_max_abs=(ref - replay).abs().max().item(),
        peak_gib=torch.cuda.max_memory_allocated() / 2**30,
        outputs={f.name: sha256(f) for f in out.glob("*.safetensors")},
    )
    if cfg.get("test", True):
        meta["test"] = evaluate(net, dataset("test", checks), prior)
        log.info("Тест %s", meta["test"])
    meta["total_s"] = time.monotonic() - start


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--config", type=Path)
    cli.add_argument("--data", type=Path)
    cli.add_argument("--output-dir", required=True, type=Path)
    args = cli.parse_args()
    out = args.output_dir
    tmp = setup_system_dir(out, False)
    if os.environ.get("STAGE_SHARED"):
        torch.cuda.set_per_process_memory_fraction(0.12)
    if args.data:
        DATA = args.data
    protocol = tmp / "protocol.json"
    if args.config:
        protocol.write_bytes(args.config.read_bytes())
    config = json.loads(protocol.read_bytes())
    d = DATA / "_system"
    WARP = config.get("warp", False)
    m = json.loads((d / "manifest.json").read_bytes())
    if m["status"] == "verified" and m.get("disjoint"):
        checks = {
            "splits": {
                k: dict(count=v["n"], sha256=v["index"]) for k, v in m["splits"].items()
            }
        }
    else:
        checks = json.loads((d / "validation.json").read_bytes())
        assert (
            m["status"] == "success"
            and checks["status"] == "passed"
            and checks == m["checks"]
        )
    assert config["index"] == checks["splits"]["train"]["sha256"]
    assert torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported()
    meta = dict(
        purpose=__doc__,
        params=config,
        data=checks["splits"],
        started_at=now(),
        protocol=sha256(protocol),
        git=git_commit(Path(__file__)),
        code=sha256(Path(__file__)),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        device=os.environ.get("CUDA_VISIBLE_DEVICES", "default"),
        gpu=torch.cuda.get_device_name(),
        status="running",
    )
    write_manifest(tmp, **meta)
    try:
        learn(out, tmp, meta)
        meta.update(status="verified")
    except Exception:
        log.exception("Ошибка обучения")
        meta.update(status="failed")
        raise
    finally:
        write_manifest(tmp, **meta, finished_at=now())
