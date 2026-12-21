#!/usr/bin/env python3
"""Fetch the pinned Wav2ARKit ONNX graph and external tensor data."""
from __future__ import annotations

import argparse
import hashlib
import os
import tempfile
import urllib.request
from pathlib import Path


REVISION = "48b7d27"
BASE = f"https://huggingface.co/myned-ai/wav2arkit_cpu/resolve/{REVISION}"
FILES = {
    "wav2arkit_cpu.onnx": "cdecbfad3915dd20b2f0718942d0b8894b2ee11edcc5a9a9da45d29a46af2ed9",
    "wav2arkit_cpu.onnx.data": "c0f0364673c6e50be126b193e2b56809c16ac6bee4805aea9b8251ce53429bf8",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as reader:
        while chunk := reader.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def download(name: str, target: Path) -> None:
    url = f"{BASE}/{name}"
    digest = hashlib.sha256()
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{name}.", dir=target.parent)
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        with urllib.request.urlopen(url, timeout=120) as response, tmp.open("wb") as output:
            total = int(response.headers.get("Content-Length", 0))
            written = 0
            while chunk := response.read(8 * 1024 * 1024):
                output.write(chunk)
                digest.update(chunk)
                written += len(chunk)
                if total:
                    print(f"{name}: {written / total:.1%}", end="\r", flush=True)
        if digest.hexdigest() != FILES[name]:
            raise RuntimeError(f"SHA-256 mismatch for {name}: {digest.hexdigest()}")
        tmp.replace(target)
        print(f"{name}: verified SHA-256 {digest.hexdigest()}")
    finally:
        tmp.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--directory", type=Path, default=Path("models/wav2arkit"))
    args = parser.parse_args()
    for name in FILES:
        target = args.directory / name
        if target.exists() and sha256_file(target) == FILES[name]:
            print(f"{name}: already present and verified")
        else:
            download(name, target)


if __name__ == "__main__":
    main()
