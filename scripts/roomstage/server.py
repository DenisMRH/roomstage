#!/usr/bin/env python3
"""Сравнение режимов RoomStage в браузере и запуск predict.py на локальной GPU."""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import logging
import os
import re
import secrets
import subprocess
import sys
import threading
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo

from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CONFIG = ROOT / "config/final.json"
MODES = tuple(json.loads(CONFIG.read_bytes())["modes"])
EXAMPLE = ROOT / "examples"
MSK = ZoneInfo("Europe/Moscow")
BUSY = threading.Lock()
LIMIT = 15 * 1024**2


def weights_ready():
    manifest = ROOT / "weights/_system/manifest.json"
    return (
        manifest.is_file()
        and json.loads(manifest.read_bytes()).get("status") == "verified"
    )


def digest(data):
    return hashlib.sha256(data).hexdigest()


def now():
    return datetime.now(MSK).isoformat(timespec="seconds")


def save(folder, job):
    path = folder / "_system/manifest.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(job, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    tmp.replace(path)


def load(folder):
    return json.loads((folder / "_system/manifest.json").read_bytes())


def normalize_image(raw):
    if len(raw) > LIMIT:
        raise ValueError("Размер файла превышает 15 МБ.")
    try:
        with Image.open(io.BytesIO(raw), formats=["PNG", "JPEG", "WEBP"]) as src:
            w, h = src.size
            if (
                min(w, h) < 128
                or max(w, h) > min(w, h) * 4
                or w * h > 32_000_000
                or getattr(src, "is_animated", False)
            ):
                raise ValueError(
                    "Нужен один кадр до 32 Мп, со сторонами от 128 пикселей и пропорциями до 4 к 1."
                )
            pic = ImageOps.exif_transpose(src).convert("RGB")
            pic.thumbnail((2048, 2048), Image.Resampling.LANCZOS)
            pic.info.clear()
            out = io.BytesIO()
            pic.save(out, "PNG", compress_level=3)
            return out.getvalue(), list(pic.size)
    except (OSError, Image.DecompressionBombError, SyntaxError) as exc:
        raise ValueError(
            "Не удалось открыть изображение. Загрузите JPEG, PNG или WebP."
        ) from exc


def prepare(data, root):
    prompt, task, seed, modes = (
        data.get(k) for k in ("prompt", "task", "seed", "modes")
    )
    if (
        not isinstance(prompt, str)
        or not 0 < len(prompt.strip()) <= 600
        or "\x00" in prompt
    ):
        raise ValueError("Введите промпт длиной до 600 символов.")
    if (
        type(task) is not int
        or task not in range(3)
        or type(seed) is not int
        or not 0 <= seed < 2**32
    ):
        raise ValueError("Проверьте тип комнаты и seed от 0 до 4294967295.")
    if (
        not isinstance(modes, list)
        or not modes
        or any(m not in MODES for m in modes)
        or len(set(modes)) != len(modes)
    ):
        raise ValueError("Выберите один или несколько разных режимов.")
    raw = data.get("photo")
    if not isinstance(raw, str) or not raw:
        raise ValueError("Выберите фотографию.")
    image, size = normalize_image(base64.b64decode(raw, validate=True))
    job_id = secrets.token_hex(16)
    folder = root / job_id
    (folder / "_system").mkdir(parents=True)
    (folder / "_system/input.png").write_bytes(image)
    params = dict(
        prompt=prompt.strip(),
        task=task,
        seed=seed,
        modes=[m for m in MODES if m in modes],
        sha=digest(image),
    )
    job = dict(
        id=job_id,
        purpose="Сравнение режимов RoomStage",
        started=now(),
        size=size,
        params=params,
        config=digest(CONFIG.read_bytes()),
        code=digest(Path(__file__).read_bytes()),
        status="running",
        outputs={},
        message="Загружаем модель и строим маску",
    )
    save(folder, job)
    return folder, job


def accept_image(folder, job, row, blob):
    params = job["params"]
    mode = row["mode"]
    if (
        mode not in params["modes"]
        or digest(blob) != row["sha"]
        or row["x_hash"] != params["sha"]
        or row["task"] != params["task"]
        or row["seed"] != params["seed"]
        or row["abstain"]
        or row["mask_hash"] != job.setdefault("mask", row["mask_hash"])
    ):
        raise ValueError("Не совпали параметры сравнения или SHA-256.")
    with Image.open(io.BytesIO(blob), formats=["PNG"]) as img:
        if list(img.size) != job["size"]:
            raise ValueError("Размер PNG не совпал с исходником.")
        img.load()
    path = folder / f"{mode}.png"
    path.write_bytes(blob)
    job["outputs"][mode] = dict(sha=row["sha"], seconds=row["seconds"], file=path.name)
    job["message"] = "Получено {} из {}".format(
        len(job["outputs"]), len(params["modes"])
    )
    save(folder, job)


def execute(folder, job):
    params = job["params"]
    system = folder / "_system"
    output = system / "generation"
    prompt = system / "prompt.txt"
    try:
        prompt.write_text(params["prompt"], encoding="utf-8")
        cmd = [
            sys.executable,
            "scripts/predict.py",
            "--image",
            str(system / "input.png"),
            "--task",
            str(params["task"]),
            "--seed",
            str(params["seed"]),
            "--prompt-file",
            str(prompt),
            "--output-dir",
            str(output),
            "--modes",
            *params["modes"],
        ]
        with (system / "run.log").open("wb") as log:
            result = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            tail = (system / "run.log").read_bytes()[-2048:]
            if b"PROMPT_TOO_LONG" in tail:
                job.update(
                    status="error", message="Сократите описание до 75 токенов SDXL."
                )
                return
            result.check_returncode()
        meta = load(output)
        records = (output / "_system/records.jsonl").read_bytes()
        if (
            meta["status"] != "verified"
            or meta["config"] != job["config"]
            or meta["records"] != digest(records)
        ):
            raise ValueError("Не совпали параметры запуска.")
        rows = [json.loads(line) for line in records.splitlines()]
        if [r["mode"] for r in rows] != params["modes"]:
            raise ValueError("Неполный набор результатов.")
        if any(row["abstain"] for row in rows):
            job.update(
                status="error",
                message="Не нашлось места для мебели. Выберите фото, где видны пол и свободная стена.",
            )
            return
        for row in rows:
            path = output / "images" / f"room_0_{row['mode']}.png"
            accept_image(folder, job, row, path.read_bytes())
        job.update(status="done", message="Готово")
    except Exception:
        logging.exception("Ошибка в задании %s", job["id"])
        job.update(
            status="error",
            message=f"Проверьте CUDA и зависимости. Журнал запуска в {folder.name}/_system/run.log.",
        )
    finally:
        try:
            job.update(updated=now())
            save(folder, job)
        finally:
            BUSY.release()


class Studio(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def setup(self):
        super().setup()
        self.connection.settimeout(30)

    def reply(self, value, status=200, mime="application/json"):
        body = (
            value
            if isinstance(value, bytes)
            else json.dumps(value, ensure_ascii=False).encode()
        )
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; img-src 'self' blob: data:; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'",
        )
        self.end_headers()
        self.wfile.write(body)

    def allowed(self):
        return self.headers.get("Host") in [
            f"{host}:{self.server.server_port}" for host in ("127.0.0.1", "localhost")
        ]

    def do_GET(self):
        if not self.allowed():
            return self.reply({}, 403)
        path = urlsplit(self.path).path
        root = self.server.root
        if path == "/api/health":
            return self.reply(
                {"app": "RoomStage", "busy": BUSY.locked(), "weights": weights_ready()}
            )
        if path == "/api/history":
            files = sorted(
                root.glob("*/_system/manifest.json"),
                key=lambda f: f.stat().st_mtime,
                reverse=True,
            )
            return self.reply([load(f.parents[1]) for f in files[:30]])
        if path in ("/", "/studio.js", "/studio.css"):
            name, mime = {
                "/": ("index.html", "text/html; charset=utf-8"),
                "/studio.js": ("studio.js", "text/javascript; charset=utf-8"),
                "/studio.css": ("studio.css", "text/css; charset=utf-8"),
            }[path]
            return self.reply((HERE / name).read_bytes(), mime=mime)
        if match := re.fullmatch(r"/example/(X|A0|A|B|C|D)", path):
            file = EXAMPLE / ("room.png" if match[1] == "X" else f"{match[1]}.png")
            return self.reply(file.read_bytes(), mime="image/png")
        if match := re.fullmatch(r"/api/job/([0-9a-f]{32})(?:/(X|A0|A|B|C|D))?", path):
            folder = root / match[1]
            if (folder / "_system/manifest.json").is_file():
                if not match[2]:
                    return self.reply(load(folder))
                file = folder / (
                    "_system/input.png" if match[2] == "X" else f"{match[2]}.png"
                )
                if file.is_file():
                    return self.reply(file.read_bytes(), mime="image/png")
        return self.reply({"error": "Файл не найден."}, 404)

    def do_POST(self):
        if (
            not self.allowed()
            or self.headers.get("Origin") != "http://" + self.headers["Host"]
            or self.headers.get_content_type() != "application/json"
        ):
            return self.reply({}, 403)
        if self.path != "/api/generate":
            return self.reply({}, 404)
        if (
            self.headers.get("Transfer-Encoding")
            or not self.headers.get("Content-Length", "").isdigit()
        ):
            return self.reply({}, 400)
        length = int(self.headers["Content-Length"])
        if not 0 < length <= LIMIT * 4 // 3 + 8192:
            return self.reply({"error": "Загрузите файл до 15 МБ."}, 413)
        if not weights_ready():
            return self.reply(
                {"error": "Скачайте базовые модели по инструкции в README."}, 503
            )
        raw = self.rfile.read(length)
        if not BUSY.acquire(blocking=False):
            return self.reply(
                {"error": "Дождитесь завершения текущего запуска в истории."}, 409
            )
        try:
            data = json.loads(raw)
            if not isinstance(data, dict):
                raise ValueError("Не удалось прочитать запрос.")
            folder, job = prepare(data, self.server.root)
            response = json.loads(json.dumps(job))
            threading.Thread(target=execute, args=(folder, job), daemon=True).start()
        except Exception as exc:
            BUSY.release()
            return self.reply(
                {
                    "error": str(exc)
                    if isinstance(exc, ValueError)
                    else "Проверьте входные данные."
                },
                400,
            )
        return self.reply(response, 202)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "work/studio")
    args = parser.parse_args()
    os.umask(0o077)
    root = args.output_dir.resolve()
    system = root / "_system"
    system.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        filename=system / "server.log",
        level=logging.INFO,
        format="%(asctime)s %(message)s",
    )
    with ThreadingHTTPServer(("127.0.0.1", args.port), Studio) as server:
        server.root = root
        (system / "pid").write_text(str(os.getpid()))
        for file in root.glob("*/_system/manifest.json"):
            job = load(file.parents[1])
            if job["status"] == "running":
                job.update(
                    status="error",
                    message="Запуск прервался при перезапуске сервера.",
                )
                save(file.parents[1], job)
        logging.info("RoomStage запущен на порту %d", args.port)
        server.serve_forever()


if __name__ == "__main__":
    main()
