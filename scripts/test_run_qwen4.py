"""Tests for the Qwen4 auto-launcher argument forwarding (no GPU or model needed)."""

import contextlib
import io
import shlex
import unittest
from pathlib import Path
from unittest.mock import patch

import run_qwen4


class ForwardingTests(unittest.TestCase):
    def command(self, *extra):
        dims = run_qwen4.ModelDims("qwen4", 4, 4, 0, 256, 1024, 8, 2, 128, 0,
                                   4, 2, 64, 128, 1, 2, 2, 64, 64, 0, 0)
        with (
            patch.object(run_qwen4, "load_model_dims", return_value=dims),
            patch.object(run_qwen4, "detect_host_ram_mib", return_value=(8192, 4096)),
            patch.object(run_qwen4, "detect_cuda_gpus", return_value=[]),
            patch.object(run_qwen4, "has_amaf_only", return_value=False),
            contextlib.redirect_stdout(io.StringIO()) as out,
        ):
            model_dir = str(Path(__file__).resolve().parent)
            self.assertEqual(run_qwen4.main(["--model", model_dir, "--backend", "cpu",
                                            "--dry-run", *extra]), 0)
        command = next(line for line in out.getvalue().splitlines() if line.startswith("command  : "))
        return shlex.split(command.removeprefix("command  : "))

    def test_raw_prompt_after_separator(self):
        command = self.command("--", "--prompt", "hello world", "--no-chat", "--max-tokens", "3")
        self.assertEqual(command[-4:], ["--prompt", "hello world", "--max-tokens", "3"])
        self.assertNotIn("--chat", command)
        self.assertNotIn("--no-chat", command)

    def test_raw_prompt_without_separator(self):
        command = self.command("--prompt=hello", "--no-chat")
        self.assertEqual(command[-1], "--prompt=hello")
        self.assertNotIn("--chat", command)
        self.assertNotIn("--no-chat", command)

    def test_prompt_defaults_to_chat(self):
        self.assertEqual(self.command("--", "--prompt", "hello")[-3:], ["--prompt", "hello", "--chat"])

    def test_explicit_chat_takes_precedence(self):
        command = self.command("--", "--prompt", "hello", "--chat", "--no-chat")
        self.assertEqual(command[-3:], ["--prompt", "hello", "--chat"])
        self.assertEqual(command.count("--chat"), 1)

    def test_explicit_chat_not_duplicated(self):
        self.assertEqual(self.command("--", "--prompt", "hello", "--chat")[-3:], ["--prompt", "hello", "--chat"])

    def test_interactive_default(self):
        self.assertEqual(self.command()[-1], "--interactive")

    def test_serve_passthrough(self):
        self.assertEqual(self.command("--serve", "--", "--port", "8080")[-2:], ["--port", "8080"])

    def test_prompt_value_not_removed(self):
        self.assertEqual(self.command("--", "--prompt=--no-chat")[-2:], ["--prompt=--no-chat", "--chat"])


class KvPlacementTests(unittest.TestCase):
    """Qwen4-35B on a 4 GB GPU with 16 GB of RAM: where the KV cache and lm_head go."""

    def launch(self, *extra):
        dims = run_qwen4.ModelDims("qwen4_moe", 40, 10, 30, 2048, 248320, 256, 8, 512, 512,
                                   16, 2, 256, 128, 4, 16, 32, 128, 128, 4, 256)
        with (
            patch.object(run_qwen4, "load_model_dims", return_value=dims),
            patch.object(run_qwen4, "has_amaf_only", return_value=False),
            contextlib.redirect_stdout(io.StringIO()) as out,
        ):
            model_dir = str(Path(__file__).resolve().parent)
            self.assertEqual(run_qwen4.main(["--model", model_dir, "--backend", "cuda", "--mode", "ssd", "--sim-vram", "3783",
                                            "--sim-ram", "12300", "--sim-ram-total", "15681", "--dry-run", *extra]), 0)
        return out.getvalue()

    def test_short_context_keeps_kv_in_vram(self):
        self.assertNotIn("--kv-host", self.launch("--ctx", "4096"))

    def test_long_context_moves_kv_not_lm_head(self):
        for ctx in ("16384", "32768"):
            out = self.launch("--ctx", ctx)
            self.assertIn("--kv-host", out)
            self.assertNotIn("AMAF_Q4_HEAD_HOST=1", out)
            self.assertIn("AMAF_Q4_SSD_VRAM=", out)


if __name__ == "__main__":
    unittest.main()
