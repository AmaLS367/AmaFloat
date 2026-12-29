"""Clone lifecycle against the public model API, without importing ComfyUI."""

import ast
from pathlib import Path
import runpy
from types import SimpleNamespace
import unittest
from unittest.mock import Mock
import weakref


ROOT = Path(__file__).resolve().parents[1]
state = runpy.run_path(str(ROOT / "state.py"))["state"]


class PublicModel:
    # External writes to scheduler internals would fail, as would writing adapter state here.
    __slots__ = ("on_gpu", "loads", "offloads", "budgets", "__weakref__")

    def __init__(self):
        self.on_gpu, self.loads, self.offloads, self.budgets = False, 0, 0, []

    @property
    def baking(self):
        return False

    def set_weight_transform(self, transform):
        pass

    def set_dtype(self, dtype):
        pass

    def onload(self):
        self.on_gpu = True
        self.loads += 1

    def offload(self, **kwargs):
        self.on_gpu = False
        self.offloads += 1

    def set_budget(self, amount):
        self.budgets.append(amount)

    def profile_budget(self, *, budget_factory):
        self.budgets.append(budget_factory())


class AdapterTests(unittest.TestCase):
    def setUp(self):
        callbacks = SimpleNamespace(ON_LOAD="load", ON_PRE_RUN="run", ON_CLEANUP="cleanup", ON_DETACH="detach")
        ns = {
            "state": state, "weakref": weakref, "lora": None, "CB_KEY": "amafloat",
            "comfy": SimpleNamespace(
                model_management=SimpleNamespace(is_device_cpu=lambda d: d == "cpu"),
                patcher_extension=SimpleNamespace(CallbacksMP=callbacks)),
            "_expose_compressed_weights": lambda cm: None,
            "_cover_other_patchers": lambda *args: None,
            "_compressed_patches": lambda *args: {},
            "_drop_patched_scales": lambda cm: None,
            "_make_weight_transform": lambda *args: None,
            "_auto_budget": lambda *args: 42,
            "_layer_dtype": lambda m: None,
        }
        tree = ast.parse((ROOT / "nodes.py").read_text())
        tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_install"]
        exec(compile(tree, str(ROOT / "nodes.py"), "exec"), ns)
        self.install = ns["_install"]

    def patcher(self, cm):
        patcher = Mock(load_device="cuda")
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
