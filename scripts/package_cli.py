"""Pack the standalone executables for pip and direct download (Python 3.11+, wheel)."""
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import tomllib
import zipfile

ROOT = Path(__file__).resolve().parents[1]
version = tomllib.loads((ROOT / "Cargo.toml").read_text())["workspace"]["package"]["version"]
platform = sysconfig.get_platform().replace("-", "_").replace(".", "_")
suffix = ".exe" if sys.platform == "win32" else ""
dist = ROOT / "target/dist"
dist.mkdir(parents=True, exist_ok=True)
with tempfile.TemporaryDirectory() as tmp:
    base = Path(tmp)
    info = base / f"amafloat-{version}.dist-info"
    scripts = base / f"amafloat-{version}.data/scripts"
    info.mkdir()
    scripts.mkdir(parents=True)
    (info / "METADATA").write_text(
        f"Metadata-Version: 2.1\nName: amafloat\nVersion: {version}\n"
        "Summary: Local LLM chat, serving and lossless weight compression\n"
        "Home-page: https://github.com/AmaLS367/AmaFloat\nLicense: Apache-2.0\n\n"
        "Run `amafloat run qwen3:0.6b` to start. Requires a Vulkan GPU driver and curl.\n",
        encoding="utf-8",
    )
    (info / "WHEEL").write_text(
        "Wheel-Version: 1.0\nGenerator: AmaFloat\nRoot-Is-Purelib: false\n"
        f"Tag: py3-none-{platform}\n", encoding="utf-8",
    )
    shutil.copy(ROOT / "LICENSE", info)
    with zipfile.ZipFile(dist / f"amafloat-{platform}.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        archive.write(ROOT / "LICENSE", "LICENSE")
        for name in ("amafloat", "amafloat-run", "amafloat-serve", "amafloat-tts"):
            binary = scripts / (name + suffix)
            shutil.copy(ROOT / "target/release" / binary.name, binary)
            if sys.platform.startswith("linux"):
                subprocess.run(["strip", str(binary)], check=True)
            archive.write(binary, binary.name)
    subprocess.run([sys.executable, "-m", "wheel", "pack", str(base), "-d", str(dist)], check=True)
