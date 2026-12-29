"""Install or update the AmaFloat nodes for ComfyUI. Run it in the ComfyUI folder:

    curl -fsSL https://raw.githubusercontent.com/AmaLS367/AmaFloat/master/comfyui/install.py | python3 -

It finds ComfyUI and its Python, installs the prebuilt amafloat-torch wheel there, copies the
nodes to custom_nodes/ComfyUI-AmaFloat and checks the decoder on the GPU. Standard library only.
"""
import argparse
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

RAW = "https://raw.githubusercontent.com/AmaLS367/AmaFloat/%s/comfyui/"
# The last nodes that work with the released wheel (0.3.0): those on master need a newer one
# (--wheel). At the next amafloat-torch release: back to master, and raise requirements.txt.
RELEASED = "22486731e00e7c449ea8a989756874ec5cb66387"
FILES = ("__init__.py", "nodes.py", "lora.py", "state.py", "requirements.txt", "README.md")
FOLDER = "ComfyUI-AmaFloat"

API_CHECK = """
from amafloat import CompressedModel
from amafloat.integration import CompressedCheckpoint, WeightInfo, LoraFactor, LoraBranch, add_lora_branches, weight_transform
assert all(hasattr(CompressedModel, name) for name in ('weights', 'reset_weight', 'baking', 'profile_budget'))
"""

CHECK = """
import copy, torch, amafloat
m = torch.nn.Sequential(torch.nn.Linear(512, 512)).to(torch.bfloat16).requires_grad_(False)
m[0].weight.normal_(0, 0.02)
x = torch.randn(4, 512, dtype=torch.bfloat16, device="cuda")
want = copy.deepcopy(m).cuda()(x)
amafloat.compress(m, device="cuda", min_numel=1)
assert torch.equal(m.cuda()(x), want), "outputs differ"
"""


def fail(msg):
    sys.exit(f"\nAmaFloat was not installed: {msg}")


def is_comfyui(p):
    # ComfyUI Desktop keeps its code elsewhere: its folder has custom_nodes and models, but no main.py.
    return (p / "custom_nodes").is_dir() and ((p / "main.py").is_file() or (p / "models").is_dir())


def find_comfyui(given):
    if given:
        p = Path(given).expanduser().resolve()
        for c in (p, p / "ComfyUI"):
            if is_comfyui(c):
                return c
        fail(f"{p} is not a ComfyUI folder (no custom_nodes in it)")
    cwd = Path.cwd()
    for c in (cwd, cwd / "ComfyUI", *cwd.parents):
        if is_comfyui(c):
            return c
    # The portable build's own Python: python_embeded is next to ComfyUI.
    c = Path(sys.executable).resolve().parent.parent / "ComfyUI"
    if is_comfyui(c):
        return c
    home = Path.home()
    found = [c for c in (home / "ComfyUI", home / "Documents" / "ComfyUI") if is_comfyui(c)]
    if len(found) == 1:
        return found[0]
    if found:
        fail("found several ComfyUI folders, run this in the one to use:\n  " + "\n  ".join(map(str, found)))
    fail("ComfyUI not found. Run this in the ComfyUI folder, or add: --comfyui /path/to/ComfyUI")


def torch_cuda(python):
    """'<torch version> <CUDA or HIP version or None> <GPU available>' or None without torch."""
    code = ("import torch; v = torch.version; "
            "print(torch.__version__, v.cuda or getattr(v, 'hip', None), torch.cuda.is_available())")
    try:
        r = subprocess.run([str(python), "-c", code], capture_output=True, text=True)
    except OSError:
        return None
    return r.stdout.split()[-3:] if r.returncode == 0 else None


def find_python(root, given):
    if given:
        candidates = [Path(given).expanduser()]
    else:
        exe = Path("Scripts/python.exe" if os.name == "nt" else "bin/python")
        candidates = [root / ".venv" / exe, root / "venv" / exe, root.parent / "python_embeded" / "python.exe"]
        for var in ("VIRTUAL_ENV", "CONDA_PREFIX"):
            if os.environ.get(var):
                p = Path(os.environ[var])
                candidates += [p / exe, p / "python.exe"]
        candidates.append(Path(sys.executable))
    first_cpu = None
    for c in candidates:
        if c.is_file():
            info = torch_cuda(c)
            if info:
                # An explicit --python is authoritative. Auto-detection skips CPU-only
                # PyTorch but retains it for the existing diagnostic if no GPU build exists.
                if given or info[1] != "None":
                    return c, info
                if first_cpu is None:
                    first_cpu = (c, info)
    if first_cpu is not None:
        return first_cpu
    fail("no Python with PyTorch found for this ComfyUI. Activate ComfyUI's environment first, "
         "or add: --python /path/to/its/python")


def pip_command(python):
    if subprocess.run([str(python), "-m", "pip", "--version"], capture_output=True).returncode == 0:
        return [str(python), "-m", "pip", "install"]
    uv = shutil.which("uv")
    if uv:
        return [uv, "pip", "install", "--python", str(python)]
    if subprocess.run([str(python), "-m", "ensurepip"], capture_output=True).returncode == 0:
        return [str(python), "-m", "pip", "install"]
    fail(f"{python} has neither pip nor uv")


def node_files(released=False):
    """The files next to this script in a checkout, else the ones on GitHub: from master, or
    (`released`) those for the released wheel."""
    here = Path(globals().get("__file__", "")).resolve().parent
    if (here / "nodes.py").is_file() and (here / "install.py").is_file():
        return {f: (here / f).read_bytes() for f in FILES}
    files = {}
    for f in FILES:
        if released and f == "state.py":  # newer than those nodes
            continue
        url = RAW % (RELEASED if released else "master") + f
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                files[f] = r.read()
        except OSError as e:
            fail(f"could not download {url}: {e}")
    return files


def main():
    ap = argparse.ArgumentParser(description="Install or update the AmaFloat nodes for ComfyUI.")
    ap.add_argument("--comfyui", help="ComfyUI folder (default: found automatically)")
    ap.add_argument("--python", help="ComfyUI's Python (default: found automatically)")
    ap.add_argument("--wheel", help="install this amafloat-torch wheel instead of the released one")
    args = ap.parse_args()

    if sys.platform not in ("linux", "win32") or platform.machine().lower() not in ("x86_64", "amd64"):
        fail("the nodes need Linux or Windows on x86-64 with an NVIDIA or AMD GPU")
    root = find_comfyui(args.comfyui)
    python, (torch_version, cuda, available) = find_python(root, args.python)
    print(f"ComfyUI: {root}\nPython:  {python} (PyTorch {torch_version})", flush=True)
    if cuda == "None":
        fail("this PyTorch has neither CUDA nor ROCm support, and the nodes need an NVIDIA or AMD GPU")

    files = node_files(released=not args.wheel)
    with tempfile.TemporaryDirectory() as tmp:
        req = Path(tmp) / "requirements.txt"
        req.write_bytes(files["requirements.txt"])
        # --no-deps: torch and safetensors are ComfyUI's own, never touch them.
        what = [str(Path(args.wheel).resolve())] if args.wheel else ["-r", str(req)]
        if subprocess.run([*pip_command(python), "--no-deps", "--upgrade", *what]).returncode != 0:
            fail("the package install failed, see above" + (" (close ComfyUI and retry)" if os.name == "nt" else ""))

    # Always check compatibility before replacing a working node installation, even
    # when no GPU is visible. Unreleased nodes need a wheel built from matching sources.
    # The nodes without state.py do not use that API.
    api = subprocess.run([str(python), "-c", API_CHECK if "state.py" in files else "import amafloat"], capture_output=True, text=True)
    if api.returncode != 0:
        fail("the wheel lacks the integration API required by these nodes. Existing node files were left intact. "
             "Build a matching amafloat-torch wheel and rerun this installer with --wheel /path/to/wheel.whl.\n" + api.stderr[-1000:])

    # ComfyUI Manager names the folder in lower case: update that one instead of adding a second.
    nodes = root / "custom_nodes"
    dest = next((d for d in nodes.iterdir() if d.name.lower() == FOLDER.lower()), nodes / FOLDER)
    if dest.is_symlink():
        print(f"{dest} is a link: nodes left as they are")
    else:
        dest.mkdir(exist_ok=True)
        for f, data in files.items():
            (dest / f).write_bytes(data)

    if available != "True":
        print("\nInstalled, but PyTorch sees no GPU right now: check the driver.")
        return
    r = subprocess.run([str(python), "-c", CHECK], capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit(f"\nInstalled, but the GPU check failed (NVIDIA driver older than 550? On AMD, please report it: https://github.com/AmaLS367/AmaFloat/issues/45):\n{r.stderr[-1500:]}")
    print("\nDone, the GPU check passed. Restart ComfyUI: the nodes are in the AmaFloat category.")


if __name__ == "__main__":
    main()
