"""AmaFloat for PyTorch: lossless Huffman-coded BF16 weights in VRAM.

Weights of the large layers stay compressed on the GPU (~2/3 of BF16). Right before a
layer runs, its weight is decoded into a shared BF16 scratch buffer; the next group of
layers is decoded ahead on a side CUDA stream while the current one computes. The decoded
weights are bit-identical to the originals, so outputs are identical to the BF16 model.

    pipe = SanaPipeline.from_pretrained(repo, torch_dtype=torch.bfloat16)
    amafloat.compress(pipe.transformer)        # encodes on the CPU, blobs go to the GPU
    pipe.to("cuda")
    amafloat.set_budget(pipe.transformer)      # optional: spend free VRAM on BF16 copies
    amafloat.save(pipe.transformer, "transformer.amaf.safetensors")   # optional

Inference only: decoded weights are overwritten as soon as later layers need the buffer.
"""

from ._amaf import AmafFile
from ._model import CompressedModel, compress, compress_from, load, save, set_budget, stats

__all__ = ["AmafFile", "CompressedModel", "compress", "compress_from", "load", "save", "set_budget", "stats"]
