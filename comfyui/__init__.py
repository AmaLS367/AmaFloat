"""AmaFloat ComfyUI nodes. Install: see README.md (one command, comfyui/install.py)."""

try:
    import amafloat._amafloat  # noqa: F401
except ImportError as e:
    import os
    import sys

    req = os.path.join(os.path.dirname(os.path.abspath(__file__)), "requirements.txt")
    raise ImportError(
        f"AmaFloat: the amafloat-torch package is missing or broken ({e}). Install it into ComfyUI's Python and "
        f'restart ComfyUI:\n    "{sys.executable}" -m pip install -r "{req}"'
    ) from e

from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
