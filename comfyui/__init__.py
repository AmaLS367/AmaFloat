"""AmaFloat ComfyUI nodes. Install: see README.md (one command, comfyui/install.py)."""

try:
    from amafloat.integration import WeightInfo  # noqa: F401
except ImportError as e:
    import os
    import sys

    req = os.path.join(os.path.dirname(os.path.abspath(__file__)), "requirements.txt")
    raise ImportError(
        f"AmaFloat: amafloat-torch is missing, broken, or lacks the integration API ({e}). Install a matching wheel into ComfyUI's Python and "
        f'restart ComfyUI:\n    "{sys.executable}" -m pip install --upgrade -r "{req}"\n'
        "For unreleased nodes, use comfyui/install.py --wheel with a wheel built from the same sources."
    ) from e

from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
