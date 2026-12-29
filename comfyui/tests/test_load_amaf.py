"""Raw AmaFloat loading options without requiring ComfyUI, Torch, or a GPU."""

import ast
import functools
import inspect
import logging
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock


SOURCE = Path(__file__).resolve().parents[1] / "nodes.py"
FUNCTIONS = {"_host_streaming", "_pin_args", "_load_amaf", "load_compressed"}


class LoadAmafTests(unittest.TestCase):
    def setUp(self):
        dtype = object()
        weight = SimpleNamespace(dtype=dtype, numel=lambda: 65536)
        f = Mock()
        f.keys.return_value = ["layer.weight"]
        f.empty.return_value = weight
        f.metadata = {}
        dm = Mock()
        dm.named_modules.return_value = [("layer", object())]
        model = SimpleNamespace(
            diffusion_model=dm,
            model_config=SimpleNamespace(process_unet_state_dict=lambda sd: sd),
        )
        self.patcher = Mock()
        cm = Mock()
        cm.weights.return_value = (SimpleNamespace(name="layer", tied=[]),)
        cm.stats.return_value = {"layers": 1, "bf16_bytes": 2, "compressed_bytes": 1}
        self.compress_from = Mock(return_value=cm)
        self.args = SimpleNamespace(disable_pinned_memory=False)
        self.amafloat = SimpleNamespace(
            AmafFile=Mock(return_value=f),
            CompressedModel=lambda *, pin_memory=True: None,
            compress_from=self.compress_from,
        )
        ns = {
            "amafloat": self.amafloat,
            "AMAF_SUFFIX": ".amaf",
            "MIN_NUMEL": 65536,
            "COMPRESSIBLE": (dtype,),
            "torch": SimpleNamespace(int8=object()),
            "comfy": SimpleNamespace(
                cli_args=SimpleNamespace(args=self.args),
                model_detection=SimpleNamespace(unet_prefix_from_state_dict=lambda _: ""),
                utils=SimpleNamespace(state_dict_prefix_replace=lambda sd, *_a, **_kw: sd),
            ),
            "inspect": inspect,
            "functools": functools,
            "logging": logging,
            "_build_model": Mock(return_value=(model, self.patcher, "cuda")),
            "_compressible_module": lambda _: True,
            "_load_rest": Mock(),
            "_detach_from_comfy_ops": Mock(),
            "_install": Mock(),
        }
        tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
        tree.body = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in FUNCTIONS]
        exec(compile(tree, str(SOURCE), "exec"), ns)
        self.load = ns["load_compressed"]

    def test_raw_loader_forwards_all_streaming_modes(self):
        for mode, expected in [("auto", "auto"), ("on", True), ("off", False)]:
            with self.subTest(mode=mode):
                self.compress_from.reset_mock()
                self.assertIs(self.load("model.amaf", host_streaming=mode), self.patcher)
                self.compress_from.assert_called_once()
                self.assertEqual(self.compress_from.call_args.kwargs,
                                 {"device": "cuda", "offloaded": True, "host_streaming": expected})

    def test_raw_loader_defaults_to_auto(self):
        self.load("model.amaf")
        self.assertEqual(self.compress_from.call_args.kwargs.get("host_streaming"), "auto")

    def test_raw_loader_honors_disable_pinned_memory(self):
        self.args.disable_pinned_memory = True
        self.load("model.amaf", host_streaming="on")
        self.assertIs(self.compress_from.call_args.kwargs.get("pin_memory"), False)

    def test_raw_loader_does_not_pass_pin_option_to_older_wheel(self):
        self.args.disable_pinned_memory = True
        self.amafloat.CompressedModel = lambda: None
        self.load("model.amaf", host_streaming="on")
        self.assertNotIn("pin_memory", self.compress_from.call_args.kwargs)


if __name__ == "__main__":
    unittest.main()
