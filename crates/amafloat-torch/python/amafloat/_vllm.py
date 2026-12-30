"""vLLM plugin: serve `.amaf` models as they are.

    pip install amafloat-torch vllm
    vllm serve AmaLS367/Qwen3-0.6B-AmaFloat

vLLM calls `register` in each of its processes (entry point `vllm.general_plugins`). Only its
registration functions are used, nothing in vLLM is patched:

* a model loader for the load formats `auto` and `hf` (and `amafloat`, which insists on `.amaf`):
  a model whose weights are `.amaf` files is decoded while it is read. vLLM gets the original
  tensors, so from there on it is the original model. Any other model is read as before;
* the quantization method `amafloat` (`--quantization amafloat`), for models that do not fit: linear
  layers and an untied LM head hold their Huffman-coded weight, decoded bit-exactly before each use
  into one buffer shared by all layers. It works for `.amaf` and for other BF16 / FP16 models.

Decode and matrix product are one operator, opaque to `torch.compile` and recorded as it is by
CUDA graphs. Embeddings and the experts of MoE layers stay uncompressed.
"""

import glob
import os
import time
import weakref

import torch
import torch.nn.functional as F
from vllm.logger import init_logger
from vllm.model_executor.layers.quantization import register_quantization_config
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
from vllm.model_executor.model_loader import register_model_loader
from vllm.model_executor.model_loader.default_loader import DefaultModelLoader

from . import _amafloat as _C
from ._amaf import AmafFile
from ._model import CompressedModel, _encode, _Entry

logger = init_logger("vllm.amafloat")

NAME = "amafloat"
DTYPES = (torch.bfloat16, torch.float16)
MIN_NUMEL = 1 << 16  # smaller weights are left as they are
BLOCK = 64  # threads per decoder block, as in `CompressedModel`
PLAIN, SKINNY, INVARIANT = range(3)  # which of vLLM's BF16 products a layer would have used


class _Scratch:
    """The buffer all layers of a device decode into: as large as the largest of them. The
    decoder's descriptors (`table`) contain its address, so they are rewritten when it grows."""

    def __init__(self, device):
        self.device, self.buf, self.users = device, None, []

    def reserve(self, nbytes):
        if self.buf is not None and self.buf.numel() >= nbytes:
            return
        self.buf = None  # free the old buffer first
        self.buf = torch.empty(nbytes, dtype=torch.uint8, device=self.device)
        self.users = [(t, e) for t, e in self.users if t() is not None]
        for table, entry in self.users:
            table().copy_(self.desc(entry))

    def desc(self, e):
        d = CompressedModel._desc(e, e.blob.data_ptr(), self.buf.data_ptr(), 0, e.fmt())
        return torch.frombuffer(bytearray(d), dtype=torch.uint8)

    def table(self, e):
        self.reserve(e.nbytes())
        t = self.desc(e).to(self.device)
        self.users.append((weakref.ref(t), e))
        return t


_scratch = {}


def _scratch_of(device):
    return _scratch.setdefault(torch.device(device), _Scratch(torch.device(device)))


def _decode(table, rows, cols, blocks, dtype):
    _C.launch(table.data_ptr(), 1, blocks, BLOCK, 0, torch.cuda.current_stream(table.device).cuda_stream)
    n = rows * cols * dtype.itemsize
    return _scratch_of(table.device).buf[:n].view(dtype).view(rows, cols)


def _linear(x, blob, table, rows, cols, blocks, mode, bias=None):
    # `blob` is not read here (its address is in `table`): as an argument it stays alive and visible.
    w = _decode(table, rows, cols, blocks, x.dtype)
    if mode == INVARIANT:
        from vllm.model_executor.layers.utils import linear_batch_invariant

        return linear_batch_invariant(x, w, bias)
    if mode == SKINNY and bias is None and x.dim() == 2:
        return torch.ops.vllm.cuda_skinny_unquantized_gemm(x, w)
    return F.linear(x, w, bias)


def _linear_meta(x, blob, table, rows, cols, blocks, mode, bias=None):
    return x.new_empty((*x.shape[:-1], rows))


_lib = torch.library.Library("amafloat", "DEF")
_lib.define("linear(Tensor x, Tensor blob, Tensor table, int rows, int cols, int blocks, int mode, Tensor? bias=None) -> Tensor")
_lib.impl("linear", _linear, "CUDA")
_lib.impl("linear", _linear_meta, "Meta")


def _linear_method():
    """The class is made on first use: vLLM's layers are not to be imported by `register`."""
    global _Method
    if _Method is not None:
        return _Method

    import vllm.envs as envs
    from vllm.model_executor.layers.linear import LinearMethodBase, UnquantizedLinearMethod
    from vllm.model_executor.layers.utils import maybe_use_skinny_gemm
    from vllm.model_executor.model_loader.reload.layerwise import get_layerwise_info, initialize_online_processing
    from vllm.model_executor.parameter import ModelWeightParameter
    from vllm.model_executor.utils import set_weight_attrs

    class AmafLinearMethod(LinearMethodBase):
        # The weight is created on the meta device; vLLM puts a layer on the GPU once all its parts
        # are read and calls `process_weights_after_loading`, so one layer at a time is uncompressed.
        uses_meta_device = True

        def __init__(self):
            super().__init__()
            self.plain = UnquantizedLinearMethod()

        def create_weights(self, layer, input_size_per_partition, output_partition_sizes, input_size, output_size, params_dtype, **attrs):
            loader = attrs.pop("weight_loader")
            data = torch.empty(sum(output_partition_sizes), input_size_per_partition, dtype=params_dtype, device="meta")
            weight = ModelWeightParameter(data=data, input_dim=1, output_dim=0, weight_loader=loader)
            layer.register_parameter("weight", weight)
            set_weight_attrs(weight, attrs)
            initialize_online_processing(layer)

        def tie_weights(self, layer, embed_tokens):
            # The embedding keeps its weight, a compressed copy beside it would only add memory.
            layer.weight = embed_tokens.weight
            get_layerwise_info(layer).reset()
            layer.amaf = None
            return layer

        def process_weights_after_loading(self, layer):
            if hasattr(layer, "amaf"):
                return
            if not get_layerwise_info(layer).loaded_weights:
                raise ValueError(f"{getattr(layer, 'prefix', type(layer).__name__)}: its weight is not in the checkpoint")
            self.plain.process_weights_after_loading(layer)
            w = layer.weight.data
            layer.amaf = None
            if w.dtype not in DTYPES or w.numel() < MIN_NUMEL:
                return
            e = _Entry()
            _encode(e, w, 0, w.device, grid=False)
            if e.blob.numel() >= w.numel() * w.element_size():
                return
            maybe_use_skinny_gemm(layer)
            mode = SKINNY if getattr(layer, "use_skinny_gemm", False) else PLAIN
            if envs.VLLM_BATCH_INVARIANT:
                mode = INVARIANT
            table = _scratch_of(w.device).table(e)
            blocks = (e.slices * 32 * _C.HR + BLOCK - 1) // BLOCK
            rows, cols = w.shape
            decoded = _decode(table, rows, cols, blocks, w.dtype)
            if not torch.equal(decoded.view(torch.int16), w.view(torch.int16)):
                raise RuntimeError(f"{getattr(layer, 'prefix', type(layer).__name__)}: the compressed weight does not decode to the original")
            del layer.weight
            layer.register_parameter("weight", torch.nn.Parameter(e.blob, requires_grad=False))
            layer.register_buffer("amaf_table", table, persistent=False)
            layer.amaf = (rows, cols, blocks, mode)
            _stats[0] += w.numel() * w.element_size()
            _stats[1] += e.blob.numel()

        def apply(self, layer, x, bias=None):
            if layer.amaf is None:
                return self.plain.apply(layer, x, bias)
            return torch.ops.amafloat.linear(x, layer.weight, layer.amaf_table, *layer.amaf, bias)

    _Method = AmafLinearMethod
    return _Method


_Method = None
_stats = [0, 0]  # bytes of the compressed weights before and after


class AmafConfig(QuantizationConfig):
    def get_name(self):
        return NAME

    def get_supported_act_dtypes(self):
        return list(DTYPES)

    @classmethod
    def get_min_capability(cls):
        return 75

    @staticmethod
    def get_config_filenames():
        return []

    @classmethod
    def from_config(cls, config):
        return cls()

    def get_quant_method(self, layer, prefix):
        from vllm.model_executor.layers.linear import LinearBase
        from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead

        return _linear_method()() if isinstance(layer, (LinearBase, ParallelLMHead)) else None


class AmafModelLoader(DefaultModelLoader):
    """vLLM's default loader that also reads `.amaf` files. If a model has weights in both
    formats, the ordinary ones are used unless the load format is `amafloat`."""

    def __init__(self, load_config):
        super().__init__(load_config)
        self._found = {}

    def _files(self, model, revision, subfolder=None):
        """Local paths of the model's `.amaf` files (downloaded if needed), or []."""
        key = (model, revision, subfolder)
        if key not in self._found:
            self._found[key] = self._find(*key)
            if self.load_config.load_format == NAME and not self._found[key]:
                raise RuntimeError(f"no .amaf files in `{model}`")
        return self._found[key]

    def _find(self, model, revision, subfolder):
        from vllm.model_executor.model_loader.weight_utils import download_weights_from_hf
        from vllm.transformers_utils.repo_utils import list_filtered_repo_files

        if not os.path.isdir(model):
            sub = f"{subfolder}/" if subfolder else ""
            names = list_filtered_repo_files(model, allow_patterns=["*.amaf", "*.safetensors", "*.bin", "*.pt"], revision=revision)
            names = [n for n in names if n.startswith(sub) and "/" not in n[len(sub):]]
            if not self._wanted(names):
                return []
            model = download_weights_from_hf(model, self.load_config.download_dir, ["*.amaf"], revision, subfolder=subfolder, ignore_patterns=self.load_config.ignore_patterns)
        folder = os.path.join(model, subfolder or "")
        names = [p for ext in ("amaf", "safetensors", "bin", "pt") for p in glob.glob(os.path.join(glob.escape(folder), f"*.{ext}"))]
        return sorted(n for n in names if n.endswith(".amaf")) if self._wanted(names) else []

    def _wanted(self, names):
        amaf = [n for n in names if n.endswith(".amaf")]
        return bool(amaf) and (self.load_config.load_format == NAME or len(amaf) == len(names))

    def load_model(self, vllm_config, model_config, prefix=""):
        _stats[:] = 0, 0
        model = super().load_model(vllm_config, model_config, prefix)
        if _stats[0]:
            scratch = sum(s.buf.numel() for s in _scratch.values() if s.buf is not None)
            logger.info("AmaFloat: %.2f GiB of weights in %.2f GiB (%.1f%%), decode buffer %.2f GiB", _stats[0] / 2**30, _stats[1] / 2**30, 100 * _stats[1] / _stats[0], scratch / 2**30)
        return model

    def download_model(self, model_config):
        if not self._files(model_config.model, model_config.revision):
            super().download_model(model_config)

    def _get_weights_iterator(self, source):
        files = self._files(source.model_or_path, source.revision, source.subfolder)
        if not files:
            return super()._get_weights_iterator(source)
        if self.counter_before_loading_weights == 0.0:
            self.counter_before_loading_weights = time.perf_counter()  # for the loading time in vLLM's log
        return self._read(files, source.prefix)

    def _read(self, files, prefix):
        for path in files:
            f = AmafFile(path)
            for name in f.keys():
                yield prefix + name, f.tensor(name)


def register():
    register_quantization_config(NAME)(AmafConfig)
    for load_format in ("auto", "hf", NAME):
        register_model_loader(load_format)(AmafModelLoader)
