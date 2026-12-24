"""Fetch the minimal CUDA 12.4 compiler (nvcc + runtime headers, ~50 MB) for building amafloat-torch wheels.

    python scripts/fetch_nvcc.py DIR      # then CUDA_ROOT=DIR, DIR/bin on PATH

CUDA 12.4 and not newer: the PTX in the wheel then loads on every driver from 550 on.
"""
import hashlib
import io
import shutil
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path

BASE = "https://developer.download.nvidia.com/compute/cuda/redist/"
FILES = {
    "linux": [
        ("cuda_nvcc/linux-x86_64/cuda_nvcc-linux-x86_64-12.4.131-archive.tar.xz",
         "7ffba1ada0e4b8c17e451ac7a60d386aa2642ecd08d71202a0b100c98bd74681"),
        ("cuda_cudart/linux-x86_64/cuda_cudart-linux-x86_64-12.4.127-archive.tar.xz",
         "0483bff9a36e7a44465db3cd42874f6f70f019297dcf803fbefcbf58d7448c8f"),
        ("cuda_cccl/linux-x86_64/cuda_cccl-linux-x86_64-12.4.127-archive.tar.xz",
         "e1636f27a142d24e73dfd831c54bbf5575b498fd5900648d7372fae46f824fdf"),
    ],
    "win32": [
        ("cuda_nvcc/windows-x86_64/cuda_nvcc-windows-x86_64-12.4.131-archive.zip",
         "3b14cf8dd9dda4a3b1a9682270d46eef775f018e17650187a8a448a06111f2b8"),
        ("cuda_cudart/windows-x86_64/cuda_cudart-windows-x86_64-12.4.127-archive.zip",
         "6a1c32e68ee1a95ca17334691ff9ad1ffe7f352c24a083d55e4c96b8063b2bcb"),
        ("cuda_cccl/windows-x86_64/cuda_cccl-windows-x86_64-12.4.127-archive.zip",
         "908742d8f3c6fdd6d1d6316a7b919b5c506474f9551f491aa7335cb4f50bffbd"),
    ],
}

out = Path(sys.argv[1]).resolve()
if (out / "bin").exists():
    sys.exit(f"{out} already has a toolkit")
out.mkdir(parents=True, exist_ok=True)
for rel, sha in FILES[sys.platform]:
    data = urllib.request.urlopen(BASE + rel).read()
    if hashlib.sha256(data).hexdigest() != sha:
        sys.exit(f"checksum mismatch: {rel}")
    if rel.endswith(".zip"):
        zipfile.ZipFile(io.BytesIO(data)).extractall(out)
    else:
        tarfile.open(fileobj=io.BytesIO(data)).extractall(out, filter="tar")
    top = out / rel.rsplit("/", 1)[1].replace(".tar.xz", "").replace(".zip", "")
    shutil.copytree(top, out, dirs_exist_ok=True, symlinks=True)
    shutil.rmtree(top)
print(out)
