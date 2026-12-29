"""Installer tests without installing or importing PyTorch."""

import importlib.util
import io
import os
import tempfile
from pathlib import Path
import unittest
from unittest.mock import call, patch
from types import SimpleNamespace


spec = importlib.util.spec_from_file_location("amafloat_install", Path(__file__).resolve().parents[1] / "install.py")
installer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(installer)

CPU = ["2.9.0+cpu", "None", "False"]
CUDA = ["2.9.0+cu126", "12.6", "True"]
CUDA_UNAVAILABLE = ["2.9.0+cu126", "12.6", "False"]


class CompatibilityTests(unittest.TestCase):
    def test_incompatible_wheel_never_overwrites_nodes_even_without_visible_gpu(self):
        for info in (CUDA, CUDA_UNAVAILABLE):
            with self.subTest(gpu=info[-1]), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                dest = root / "custom_nodes" / installer.FOLDER
                dest.mkdir(parents=True)
                original = dest / "nodes.py"
                original.write_bytes(b"working nodes")
                results = [SimpleNamespace(returncode=0), SimpleNamespace(returncode=1, stderr="missing API")]
                with (
                    patch.object(installer.sys, "argv", ["install.py"]),
                    patch.object(installer.sys, "platform", "linux"),
                    patch.object(installer.platform, "machine", return_value="x86_64"),
                    patch.object(installer, "find_comfyui", return_value=root),
                    patch.object(installer, "find_python", return_value=(Path("python"), info)),
                    patch.object(installer, "node_files", return_value={"requirements.txt": b"amafloat-torch>=0.3.0", "nodes.py": b"new nodes", "state.py": b""}),
                    patch.object(installer, "pip_command", return_value=["pip", "install"]),
                    patch.object(installer.subprocess, "run", side_effect=results) as run,
                    patch("sys.stdout", new_callable=io.StringIO),
                ):
                    with self.assertRaisesRegex(SystemExit, "--wheel"):
                        installer.main()
                self.assertEqual(original.read_bytes(), b"working nodes")
                self.assertIn("--upgrade", run.call_args_list[0].args[0])
                self.assertEqual(run.call_args_list[1].args[0][-1], installer.API_CHECK)


class FindPythonTests(unittest.TestCase):
    def setUp(self):
        self.root = Path("comfyui-model-test")
        exe = Path("Scripts/python.exe" if os.name == "nt" else "bin/python")
        self.venv = self.root / ".venv" / exe
        self.second = self.root / "venv" / exe
        self.system = Path("system-python")
        self.portable = self.root.parent / "python_embeded" / "python.exe"

    def select(self, infos, given=None):
        with (
            patch.dict(os.environ, {}, clear=True),
            patch.object(installer.sys, "executable", str(self.system)),
            patch.object(Path, "is_file", autospec=True, side_effect=lambda path: path in infos),
            patch.object(installer, "torch_cuda", side_effect=infos.get) as probe,
        ):
            result = installer.find_python(self.root, given)
        return result, probe

    def test_cpu_only_first_candidate_does_not_hide_cuda_python(self):
        result, probe = self.select({self.venv: CPU, self.second: CUDA})
        self.assertEqual(result, (self.second, CUDA))
        self.assertEqual([call.args[0] for call in probe.call_args_list], [self.venv, self.second])

    def test_windows_portable_candidate_after_cpu(self):
        result, _ = self.select({self.venv: CPU, self.portable: CUDA})
        self.assertEqual(result, (self.portable, CUDA))

    def test_explicit_python_is_authoritative_even_if_cpu_only(self):
        result, probe = self.select({self.venv: CPU, self.second: CUDA}, given=str(self.venv))
        self.assertEqual(result, (self.venv, CPU))
        probe.assert_called_once_with(self.venv)

    def test_only_cpu_build_preserves_existing_diagnostic_path(self):
        result, _ = self.select({self.venv: CPU, self.second: CPU})
        self.assertEqual(result, (self.venv, CPU))

    def test_cuda_build_without_visible_gpu_keeps_preferred_environment(self):
        result, probe = self.select({self.venv: CUDA_UNAVAILABLE, self.second: CUDA})
        self.assertEqual(result, (self.venv, CUDA_UNAVAILABLE))
        probe.assert_called_once_with(self.venv)

    def test_no_pytorch_keeps_existing_no_pytorch_error(self):
        with self.assertRaisesRegex(SystemExit, "no Python with PyTorch found"):
            self.select({self.venv: None})


class NodeFilesTests(unittest.TestCase):
    def test_checkout_reads_sibling_files_without_network(self):
        with tempfile.TemporaryDirectory() as temp:
            checkout = Path(temp)
            script = checkout / "install.py"
            script.touch()
            expected = {name: name.encode() for name in installer.FILES}
            for name, data in expected.items():
                (checkout / name).write_bytes(data)
            with (
                patch.object(installer, "__file__", str(script)),
                patch.object(installer.urllib.request, "urlopen", side_effect=AssertionError("unexpected download")) as fetch,
            ):
                self.assertEqual(installer.node_files(), expected)
                fetch.assert_not_called()

    def test_without_checkout_uses_master_fallback(self):
        with tempfile.TemporaryDirectory() as temp:
            script = Path(temp) / "install.py"
            expected = {name: name.encode() for name in installer.FILES}
            with (
                patch.object(installer, "__file__", str(script)),
                patch.object(
                    installer.urllib.request,
                    "urlopen",
                    side_effect=lambda url, timeout: io.BytesIO(expected[url.rsplit("/", 1)[-1]]),
                ) as fetch,
            ):
                self.assertEqual(installer.node_files(), expected)
                self.assertEqual(
                    fetch.call_args_list,
                    [
                        call("https://raw.githubusercontent.com/AmaLS367/AmaFloat/master/comfyui/" + name, timeout=60)
                        for name in installer.FILES
                    ],
                )

    def test_released_wheel_gets_the_nodes_made_for_it(self):
        with tempfile.TemporaryDirectory() as temp:
            with (
                patch.object(installer, "__file__", str(Path(temp) / "install.py")),
                patch.object(installer.urllib.request, "urlopen", side_effect=lambda url, timeout: io.BytesIO(b"x")) as fetch,
            ):
                files = installer.node_files(released=True)
        self.assertEqual(set(files), set(installer.FILES) - {"state.py"})
        self.assertTrue(all(f"/{installer.RELEASED}/comfyui/" in c.args[0] for c in fetch.call_args_list))


if __name__ == "__main__":
    unittest.main()
