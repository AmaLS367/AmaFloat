"""Clone lifecycle against the public model API, without importing ComfyUI."""

import ast
import functools
import io
import logging
from pathlib import Path
import runpy
from types import SimpleNamespace
import unittest
from unittest.mock import Mock
import weakref


ROOT = Path(__file__).resolve().parents[1]
STATE = runpy.run_path(str(ROOT / "state.py"))
state = STATE["state"]
FUNCTIONS = ("_install", "_offload", "_compressed", "_bytes_to_load", "_free_vram", "_make_room", "_wrap_loader")
GIB = 1 << 30


class PublicModel:
    # External writes to scheduler internals would fail, as would writing adapter state here.
    __slots__ = ("on_gpu", "loads", "offloads", "budgets", "baking", "transform", "device", "host_streaming", "size", "__weakref__")

    def __init__(self):
        self.on_gpu, self.loads, self.offloads, self.budgets = False, 0, 0, []
        self.baking, self.transform, self.device, self.host_streaming, self.size = False, None, "cuda", False, 4 * GIB

    def weights(self):
        return ()

    def stats(self):
        return {"compressed_bytes": self.size}

    def bake(self, names, room):
        self.baking = True

    def set_weight_transform(self, transform):
        self.transform, self.baking = transform, False

    def set_dtype(self, dtype):
        pass

    def onload(self):
        self.on_gpu = True
        self.loads += 1

    def offload(self, patched=True):
        self.on_gpu = False
        self.baking = self.baking and patched
        self.offloads += 1

    def set_budget(self, amount):
        self.budgets.append(amount)

    def profile_budget(self, *, budget_factory):
        self.budgets.append(budget_factory())


class AdapterTests(unittest.TestCase):
    def sysfs(self, path):
        if self.vram_used is None:
            raise FileNotFoundError(path)
        assert path == "/sys/bus/pci/devices/0000:08:00.0/mem_info_vram_used"
        return io.StringIO(f"{self.vram_used}\n")

    def setUp(self):
        self.vram_used = None
        callbacks = SimpleNamespace(ON_LOAD="load", ON_PRE_RUN="run", ON_CLEANUP="cleanup", ON_DETACH="detach")
        self.free, self.ram, self.patches = 24 * GIB, 64 * GIB, {}
        self.mm = SimpleNamespace(
            is_device_cpu=lambda d: d == "cpu", get_total_memory=lambda d: 64 * GIB, get_free_memory=lambda d: self.free,
            minimum_inference_memory=lambda: GIB, extra_reserved_memory=lambda: 0, soft_empty_cache=lambda: None,
            current_loaded_models=[], free_memory=Mock(), load_models_gpu=Mock())
        self.comfy_loader = self.mm.load_models_gpu
        del self.comfy_loader._amafloat
        ns = {
            "state": state, "models": STATE["models"], "weakref": weakref, "functools": functools, "lora": None, "CB_KEY": "amafloat",
            "torch": SimpleNamespace(device=lambda name: name, cuda=SimpleNamespace(
                get_device_properties=lambda d: SimpleNamespace(total_memory=24 * GIB, pci_domain_id=0, pci_bus_id=8, pci_device_id=0),
                memory_reserved=lambda d: GIB, memory_allocated=lambda d: 0)),
            "open": self.sysfs, "logging": logging, "_loading": set(),
            "_host_room": lambda: self.ram,
            "comfy": SimpleNamespace(
                model_management=self.mm,
                patcher_extension=SimpleNamespace(CallbacksMP=callbacks)),
            "_expose_compressed_weights": lambda cm: None,
            "_cover_other_patchers": lambda *args: None,
            "_compressed_patches": lambda *args: self.patches,
            "_drop_patched_scales": lambda cm: None,
            "_make_weight_transform": lambda selected, dynamic: selected or None,
            "_auto_budget": lambda *args: 42,
            "_layer_dtype": lambda m: None,
        }
        tree = ast.parse((ROOT / "nodes.py").read_text())
        tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in FUNCTIONS]
        exec(compile(tree, str(ROOT / "nodes.py"), "exec"), ns)
        self.install = ns["_install"]
        ns["_wrap_loader"]()
        self.load = self.mm.load_models_gpu

    def patcher(self, cm):
        patcher = Mock(load_device="cuda", patches_uuid="lora")
        patcher.model.diffusion_model._amafloat = cm
        patcher.model.parameters.return_value = []
        patcher.model_patches_models.return_value = []
        patcher.is_dynamic.return_value = False
        callbacks = {}
        patcher.add_callback_with_key.side_effect = lambda kind, key, fn: callbacks.update({kind: fn})
        self.install(patcher, cm, -1, 1024)
        return patcher, callbacks

    def test_clone_detach_does_not_evict_active_model(self):
        cm = PublicModel()
        first, one = self.patcher(cm)
        second, two = self.patcher(cm)
        one["run"](first)
        two["run"](second)
        one["detach"](first)
        self.assertTrue(cm.on_gpu)
        self.assertEqual(cm.offloads, 0)
        two["detach"](second)
        self.assertFalse(cm.on_gpu)
        self.assertEqual(cm.offloads, 1)
        one["run"](first)
        self.assertTrue(cm.on_gpu)
        self.assertEqual(cm.loads, 2)
        self.assertEqual(cm.budgets, [42, 42, 42])

    def other(self, size):
        """A model without AmaFloat, e.g. a VAE."""
        patcher = Mock(load_device="cuda")
        patcher.model = SimpleNamespace()
        patcher.model_size.return_value, patcher.loaded_size.return_value = size, 0
        patcher.model_patches_models.return_value = []
        return patcher

    def test_patched_weights_survive_an_unload(self):
        self.patches = {"layer": "lora"}
        cm = PublicModel()
        patcher, on = self.patcher(cm)
        on["run"](patcher)
        on["cleanup"](patcher)
        on["detach"](patcher)
        self.assertFalse(cm.on_gpu)
        self.assertTrue(cm.baking)
        on["load"](patcher, "cuda")
        self.assertTrue(cm.on_gpu and cm.baking)
        patcher.patches_uuid = "another lora"
        cm.transform = "of the first LoRA"
        on["load"](patcher, "cuda")
        self.assertEqual(cm.transform, self.patches)

    def test_patched_weights_are_dropped_when_ram_is_short(self):
        self.patches = {"layer": "lora"}
        cm = PublicModel()
        patcher, on = self.patcher(cm)
        on["run"](patcher)
        self.ram = 10 * GIB
        on["detach"](patcher)
        self.assertFalse(cm.on_gpu or cm.baking)
        self.assertIsNone(cm.transform)

    def test_detach_before_a_reload_keeps_the_weights(self):
        cm = PublicModel()
        patcher, on = self.patcher(cm)
        on["run"](patcher)
        on["cleanup"](patcher)
        self.comfy_loader.side_effect = lambda *args, **kw: on["detach"](patcher, False)
        self.load([patcher])
        self.assertTrue(cm.on_gpu)
        on["detach"](patcher, False)  # a deleted clone
        self.assertFalse(cm.on_gpu)

    def test_idle_model_makes_room_for_the_vae(self):
        cm = PublicModel()
        patcher, on = self.patcher(cm)
        on["run"](patcher)
        self.free = 3 * GIB
        vae = self.other(GIB)
        self.load([vae], memory_required=5 * GIB)
        self.assertTrue(cm.on_gpu, "sampling")
        on["cleanup"](patcher)
        self.load([vae], memory_required=GIB)
        self.assertTrue(cm.on_gpu, "fits beside it")
        self.load([vae], memory_required=5 * GIB)
        self.assertFalse(cm.on_gpu)
        self.comfy_loader.assert_called_with([vae], 5 * GIB)

    def test_room_is_made_for_the_compressed_weights(self):
        cm = PublicModel()
        patcher, on = self.patcher(cm)
        state(cm)
        self.load([patcher], memory_required=GIB)
        self.mm.free_memory.assert_not_called()
        self.free = 5 * GIB
        self.load([patcher], memory_required=GIB)
        amount, device = self.mm.free_memory.call_args.args
        self.assertGreater(amount, 1 << 50, "idle models go completely")
        self.assertEqual(device, "cuda")

    def test_warns_when_the_model_cannot_fit(self):
        # Issue #45: MiniMax H3 int8, 124 frames on a 24 GB card. 864x480 fits, 1344x768 does not.
        cm = PublicModel()
        cm.size = 17500 << 20
        patcher, on = self.patcher(cm)
        state(cm)
        self.free = 22400 << 20
        with self.assertNoLogs(level="WARNING"):
            self.load([patcher], memory_required=6560 << 20, minimum_memory_required=3280 << 20)
        self.mm.free_memory.assert_called_once()
        with self.assertLogs(level="WARNING") as logs:
            self.load([patcher], memory_required=16328 << 20, minimum_memory_required=8164 << 20)
        self.assertIn("host_streaming", logs.output[0])
        cm.host_streaming = True
        with self.assertNoLogs(level="WARNING"):
            self.load([patcher], memory_required=16328 << 20, minimum_memory_required=8164 << 20)

    def test_amd_driver_knows_what_the_desktop_uses(self):
        cm = PublicModel()
        patcher, on = self.patcher(cm)
        state(cm)
        self.free = 7 * GIB
        self.load([patcher], memory_required=GIB)
        self.mm.free_memory.assert_not_called()
        self.vram_used = 20 * GIB  # 4 GiB free + 1 GiB cached by PyTorch
        self.load([patcher], memory_required=GIB)
        self.mm.free_memory.assert_called_once()

    def test_adapter_state_is_shared_only_for_the_same_model(self):
        first, second = PublicModel(), PublicModel()
        state(first).running = True
        self.assertTrue(state(first).running)
        self.assertFalse(state(second).running)
        ref = weakref.ref(first)
        del first
        self.assertIsNone(ref())


if __name__ == "__main__":
    unittest.main()
