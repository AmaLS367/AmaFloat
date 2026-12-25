"""Several LoRAs on one compressed model.

The tensors of every loaded LoRA are kept Huffman-coded in host memory. Those of the active
ones are also on the GPU, still compressed, and are decoded together with the layer they
belong to. A plain LoRA runs beside its layer, `W x + s * B(A x)`: the base weights stay as
they are, so changing its strength costs nothing."""

import torch
import torch.nn.functional as F
from torch import nn


def _is_conv(m):
    return isinstance(m, nn.modules.conv._ConvNd)


class Branch:
    """A LoRA beside one Linear or Conv layer. `down`, `up`, `mid` and `bias` are `_Factor`s.
    `out_slice` / `in_slice`: (offset, length) of the output / input features it covers."""

    __slots__ = ("down", "up", "mid", "bias", "scale", "out_slice", "in_slice")

    def __init__(self, down=None, up=None, mid=None, bias=None, scale=1.0, out_slice=None, in_slice=None):
        self.down, self.up, self.mid, self.bias = down, up, mid, bias
        self.scale, self.out_slice, self.in_slice = scale, out_slice, in_slice

    def factors(self):
        return [f for f in (self.down, self.up, self.mid, self.bias) if f is not None]

    def __call__(self, m, x):
        conv = _is_conv(m)
        y = None
        if self.down is not None:
            if self.in_slice is not None:
                x = x.narrow(1 if conv else -1, *self.in_slice)
            down, up = self.down.view.to(x.dtype), self.up.view.to(x.dtype)
            if conv:
                ones = (1,) * len(m.kernel_size)
                convnd = (F.conv1d, F.conv2d, F.conv3d)[len(ones) - 1]
                up = up.reshape(up.shape[0], up.shape[1], *ones)
                if self.mid is not None:
                    h = m._conv_forward(convnd(x, down.reshape(*down.shape[:2], *ones)), self.mid.view.to(x.dtype), None)
                else:  # with the layer's stride, padding and dilation
                    h = m._conv_forward(x, down.reshape(down.shape[0], -1, *m.kernel_size), None)
                y = convnd(h, up)
            else:
                y = F.linear(F.linear(x, down), up)
        if self.bias is not None:
            b = self.bias.view.to(x.dtype)
            b = b.reshape(-1, *[1] * len(m.kernel_size)) if conv else b
            y = b if y is None else y + b
        return y


def add_branches(m, x, out, branches):
    """The layer's output `out` plus the branches [(Branch, strength)] for its input `x`."""
    for b, strength in branches:
        y = b(m, x).to(out.dtype)
        if b.out_slice is None:
            out = torch.add(out, y, alpha=b.scale * strength)
        else:
            out = out.clone()
            out.narrow(1 if _is_conv(m) else -1, *b.out_slice).add_(y, alpha=b.scale * strength)
    return out
