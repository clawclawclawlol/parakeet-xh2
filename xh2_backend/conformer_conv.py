"""Parakeet's masked Conformer convolution residual inside an XH2 compute block."""

import numpy as np

from .compiler import _constant, _layernorm, _matmul
from mlir_hmcc import ir
from mlir_hmcc.dialects import hmir, xh2


def _pointwise(value, weight):
    # NeMo's Conv1d [Co, Ci, 1] becomes a constant [Ci, Co] projection.
    matrix = weight[:, :, 0].T.astype(np.float16)
    shape = [*value.type.shape[:-1], matrix.shape[-1]]
    output = ir.RankedTensorType.get(shape, ir.F16Type.get())
    return _matmul({"src": [0, 1]}, [value, _constant(matrix)], output, {1: matrix})


def conv(x, weights, frames, valid):
    """Use one layer's prefix-stripped FP32 checkpoint weights and a static frame mask."""
    if not 0 <= valid <= frames or tuple(x.type.shape) != (1, frames, 1024):
        raise ValueError(f"Invalid frame count {valid}/{frames} or residual shape {x.type.shape}")
    norm = _layernorm(
        {"axes": [2], "eps": 1e-5},
        [x, _constant(weights["norm_conv.weight"]), _constant(weights["norm_conv.bias"])],
        x.type,
    )
    pair = _pointwise(norm, weights["conv.pointwise_conv1.weight"])

    def half(start):
        return hmir.SliceOp(x.type, pair, [0, 0, start], [1, frames, start + 1024], [1, 1, 1]).result

    gate = hmir.UnaryOp(x.type, half(1024), func=hmir.UnaryFunc.Sigmoid).result
    gated = hmir.BinaryOp(x.type, half(0), gate, binary_type=hmir.BinaryType.Mul).result
    if valid < frames:
        mask = (np.arange(frames) < valid).astype(np.float16).reshape(1, frames, 1)
        gated = hmir.BinaryOp(x.type, gated, _constant(mask), binary_type=hmir.BinaryType.Mul).result

    # Fold eval BatchNorm into the depthwise taps before FP16 conversion.
    scale = weights["conv.batch_norm.weight"] / np.sqrt(weights["conv.batch_norm.running_var"] + 1e-5)
    bias = weights["conv.batch_norm.bias"] - weights["conv.batch_norm.running_mean"] * scale
    taps = weights["conv.depthwise_conv.weight"].transpose(1, 2, 0) * scale
    padding = ir.DenseI64ArrayAttr.get([0, 4])
    filtered = xh2.DepthwiseConvOp(
        x.type, gated, _constant(taps.astype(np.float16)), [1, 1], padding, padding,
        bias=_constant(bias.astype(np.float16)),
    ).result
    activated = hmir.UnaryOp(x.type, filtered, func=hmir.UnaryFunc.SiLU).result
    projected = _pointwise(activated, weights["conv.pointwise_conv2.weight"])
    return hmir.BinaryOp(x.type, x, projected, binary_type=hmir.BinaryType.Add).result
