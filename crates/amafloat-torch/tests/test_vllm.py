"""The vLLM plugin without a model: which files the loader takes, and the operator."""
import os
import shutil
import subprocess

import pytest
import torch
from safetensors.torch import save_file

pytest.importorskip("vllm")

from amafloat import _vllm  # noqa: E402
from amafloat._model import _encode, _Entry  # noqa: E402

gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def loader(load_format="auto"):
    from vllm.config.load import LoadConfig

    return _vllm.AmafModelLoader(LoadConfig(load_format=load_format))


def touch(folder, *names):
    for n in names:
        (folder / n).parent.mkdir(exist_ok=True)
        (folder / n).touch()


def test_register():
    from vllm.config.load import LoadConfig
    from vllm.model_executor.layers.quantization import get_quantization_config
    from vllm.model_executor.model_loader import get_model_loader

    _vllm.register()
    _vllm.register()  # vLLM may call it more than once
    assert get_quantization_config("amafloat") is _vllm.AmafConfig
    for f in ("auto", "hf", "amafloat"):
        assert type(get_model_loader(LoadConfig(load_format=f))) is _vllm.AmafModelLoader


def test_files(tmp_path):
    touch(tmp_path, "model-00002-of-00002.amaf", "model-00001-of-00002.amaf", "config.json", "other/x.safetensors")
    names = [p.rsplit("/", 1)[1] for p in loader()._files(str(tmp_path), None)]
    assert names == ["model-00001-of-00002.amaf", "model-00002-of-00002.amaf"]


def test_files_of_both_formats(tmp_path):
    touch(tmp_path, "model.amaf", "model.safetensors")
    assert loader()._files(str(tmp_path), None) == []
    assert loader("amafloat")._files(str(tmp_path), None) == [str(tmp_path / "model.amaf")]


def test_no_amaf_files(tmp_path):
    touch(tmp_path, "model.safetensors")
    assert loader()._files(str(tmp_path), None) == []
    with pytest.raises(RuntimeError, match="no .amaf files"):
        loader("amafloat")._files(str(tmp_path), None)


def test_remote_files(monkeypatch, tmp_path):
    from vllm.model_executor.model_loader import weight_utils
    from vllm.transformers_utils import repo_utils

    touch(tmp_path, "model.amaf", "sub/part.amaf")
    asked = []
    monkeypatch.setattr(repo_utils, "list_filtered_repo_files", lambda *a, **k: ["model.amaf", "sub/part.amaf"])
    monkeypatch.setattr(weight_utils, "download_weights_from_hf", lambda *a, **k: asked.append(a[2]) or str(tmp_path))
    assert loader()._files("someone/model", None) == [str(tmp_path / "model.amaf")]
    assert loader()._files("someone/model", None, "sub") == [str(tmp_path / "sub" / "part.amaf")]
    assert asked == [["*.amaf"]] * 2


def compressed(rows, cols, dtype=torch.bfloat16):
    w = (torch.randn(rows, cols, generator=torch.Generator().manual_seed(rows)) * 0.02).to(dtype).cuda()
    e = _Entry()
    _encode(e, w, 0, "cuda", grid=False)
    table = _vllm._scratch_of(w.device).table(e)
    return w, (e.blob, table, rows, cols, (e.slices * 32 * 4 + 63) // 64, _vllm.PLAIN)


@gpu
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_linear_is_exact(dtype):
    small, a = compressed(300, 520, dtype)
    large, b = compressed(1000, 2048, dtype)  # the shared buffer grows: the first table must follow
    bias = torch.randn(300, dtype=dtype, device="cuda")
    for w, args, bs in ((small, a, bias), (large, b, None), (small, a, None)):
        x = torch.randn(3, 7, w.shape[1], dtype=dtype, device="cuda")
        assert torch.equal(torch.ops.amafloat.linear(x, *args, bs), torch.nn.functional.linear(x, w, bs))


@gpu
def test_cuda_graph_and_compile():
    w1, a = compressed(512, 512)
    w2, b = compressed(512, 512 + 256)
    lin, plain = torch.ops.amafloat.linear, torch.nn.functional.linear

    def f(x):
        return lin(torch.cat([lin(x, *a).relu(), x[:, :256]], 1), *b)

    def ref(x):
        return plain(torch.cat([plain(x, w1).relu(), x[:, :256]], 1), w2)

    x = torch.randn(4, 512, dtype=torch.bfloat16, device="cuda")
    assert torch.equal(f(x), ref(x))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        y = f(x)
    for seed in range(3):
        x.copy_(torch.randn(x.shape, generator=torch.Generator().manual_seed(seed)))
        graph.replay()
        assert torch.equal(y, ref(x))
    g = torch.compile(f, fullgraph=True, dynamic=True)
    for n in (4, 9):
        x = torch.randn(n, 512, dtype=torch.bfloat16, device="cuda")
        assert torch.equal(g(x), ref(x))


def test_weights_are_the_original_ones(tmp_path):
    cli = os.environ.get("AMAFLOAT_CLI") or shutil.which("amafloat")
    if cli is None:
        pytest.skip("needs the amafloat CLI (AMAFLOAT_CLI or PATH)")
    tensors = {"a.weight": torch.randn(300, 512).to(torch.bfloat16), "b.weight": torch.randn(64, 64).half(), "c": torch.arange(10.0)}
    save_file(tensors, tmp_path / "model.safetensors")
    subprocess.run([cli, "compress", tmp_path / "model.safetensors", tmp_path / "model.amaf"], check=True)
    got = dict(loader("amafloat")._read([str(tmp_path / "model.amaf")], "x."))
    assert got.keys() == {"x." + k for k in tensors}
    for k, t in tensors.items():
        assert got["x." + k].dtype == t.dtype and torch.equal(got["x." + k], t)
