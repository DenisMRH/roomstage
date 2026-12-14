#!/usr/bin/env python3
"""Проверка хешей, учёт запусков и защита результатов от перезаписи."""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

MSK = ZoneInfo("Europe/Moscow")
log = logging.getLogger(Path(__file__).stem)


def sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def git_commit(path: Path) -> str | None:
    try:
        return subprocess.run(
            ["git", "-C", str(path.parent), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def setup_system_dir(output_dir: Path, overwrite: bool) -> Path:
    system_dir = output_dir / "_system"
    manifest = system_dir / "manifest.json"
    if manifest.exists() and not overwrite:
        sys.exit(
            f"Результат уже существует ({manifest}). Выберите другой --output-dir."
        )
    system_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.StreamHandler(sys.stderr),
            logging.FileHandler(system_dir / "run.log", encoding="utf-8"),
        ],
    )
    return system_dir


def write_manifest(system_dir: Path, **fields) -> None:
    path = system_dir / "manifest.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(fields, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    tmp.replace(path)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, default=str, indent=2) + "\n")
    tmp.replace(path)


def read(path):
    return json.loads(Path(path).read_bytes())


def lines(path):
    return [json.loads(s) for s in Path(path).read_text().splitlines()]


def append(path, x):
    with Path(path).open("a") as f:
        print(json.dumps(x, default=str, ensure_ascii=False), file=f)


def now():
    return datetime.now(MSK).isoformat(timespec="seconds")


@contextlib.contextmanager
def run(args, script, purpose):
    if not __debug__:
        raise RuntimeError("Проверки assert обязательны")
    tmp = setup_system_dir(args.output_dir, False)
    start = time.monotonic()
    meta = dict(
        purpose=purpose,
        started=now(),
        params=vars(args),
        code=sha256(Path(script)),
        git=git_commit(Path(script).resolve()),
        status="running",
    )
    write_manifest(tmp, **meta)
    try:
        yield meta
        meta.update(status="verified")
    except BaseException:
        meta.update(status="failed")
        logging.exception("Ошибка")
        raise
    finally:
        write_manifest(tmp, **meta, finished=now(), elapsed=time.monotonic() - start)
