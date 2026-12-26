"""Static XH2 lowering of Parakeet's relative-position attention residual."""

import math

import numpy as np

from .compiler import _constant, _layernorm, _matmul, hmir, ir, xh2


def _fp16(shape):
    return ir.RankedTensorType.get(shape, ir.F16Type.get())


def _reshape(value, *shape):
    return hmir.ReshapeOp(_fp16(shape), value, shape).result


def _permute(value, *order):
    shape = [value.type.shape[i] for i in order]
    return hmir.PermuteOp(_fp16(shape), value, order).result


def _slice(value, start, end):
    shape = [hi - lo for lo, hi in zip(start, end, strict=True)]
    return hmir.SliceOp(_fp16(shape), value, start, end, [1] * len(shape)).result


def _dot(left, right, *, linear=False):
    shape = (*left.type.shape[:-1], right.type.shape[-1])
    # The compiler selects LinearOp for a frozen rank-two RHS, MatmulOp otherwise.
    return _matmul({"src": [0, 1]}, [left, right], _fp16(shape), {1: right} if linear else {})


def _add(left, right):
    return hmir.BinaryOp(left.type, left, right, hmir.BinaryType.Add).result


def _relative_positions(weight, frames, heads, depth):
    """Fold static sinusoids and their projection into constants at compile time."""
    width = heads * depth
    pos = np.arange(frames - 1, -frames, -1, dtype=np.float32)[:, None]
    div = np.exp(np.arange(0, width, 2, dtype=np.float32) * -(math.log(10000.0) / width))
    table = np.zeros((2 * frames, width), dtype=np.float32)
    # First row of zeros supplies the leading column needed for relative shift.
    table[1:, 0::2] = np.sin(pos * div)
    table[1:, 1::2] = np.cos(pos * div)
    projection = table @ weight.astype(np.float32).T
    return projection.reshape(1, 2 * frames, heads, depth).transpose(0, 2, 3, 1).astype(np.float16)


def attention(x, weights, frames, valid):
    """Return residual + attention(LayerNorm(residual)) for a fixed masked bucket."""
    heads, depth = weights["self_attn.pos_bias_u"].shape
    width = heads * depth
    if tuple(x.type.shape) != (1, frames, width) or not 0 < valid <= frames:
        raise ValueError(f"Invalid attention input {x.type.shape}, frames={frames}, valid={valid}")

    def constant(name):
        return _constant(weights[name].astype(np.float16))

    def projection(value, name):
        matrix = weights[f"self_attn.linear_{name}.weight"].T.astype(np.float16)
        return _dot(value, _constant(matrix), linear=True)

    def project_heads(name):
        result = projection(hidden, name)
        return _permute(_reshape(result, 1, frames, heads, depth), 0, 2, 1, 3)

    def query_bias(name):
        return _reshape(constant(f"self_attn.pos_bias_{name}"), 1, heads, 1, depth)

    hidden = _layernorm(
        {"axes": [2], "eps": 1e-5},
        [x, constant("norm_self_att.weight"), constant("norm_self_att.bias")], x.type,
    )
    q, k, v = (project_heads(name) for name in ("q", "k", "v"))
    content = _dot(_add(q, query_bias("u")), _permute(k, 0, 1, 3, 2))
    positions = _relative_positions(weights["self_attn.linear_pos.weight"], frames, heads, depth)
    shifted = _dot(_add(q, query_bias("v")), _constant(positions))

    # Slice the padded scores so row i starts at column T-i of its original row.
    span = 2 * frames - 1
    flat = _reshape(shifted, 1, heads, frames * (span + 1))
    window = _slice(flat, [0, 0, frames], [1, heads, frames * (span + 1)])
    relative = _slice(_reshape(window, 1, heads, frames, span), [0] * 4, [1, heads, frames, frames])
    scores = _add(content, relative)
    scale = _constant(np.full((1, 1, 1, 1), depth ** -0.5, np.float16))
    scores = hmir.BinaryOp(scores.type, scores, scale, hmir.BinaryType.Mul).result
    mask = np.zeros((1, 1, 1, frames), dtype=np.float16)
    mask[..., valid:] = -10000.0
    masked = _add(scores, _constant(mask))
    probs = xh2.SoftmaxOp(masked.type, masked, xh2.SoftmaxType.Normal, axis=3).result

    # BFP16 packs the contracting dimension in groups of 64.
    aligned = (frames + 63) // 64 * 64
    if aligned != frames:
        probs = hmir.PadOp(_fp16([1, heads, frames, aligned]), probs, [0]*4, [0, 0, 0, aligned-frames], 0).result
        v = hmir.PadOp(_fp16([1, heads, aligned, depth]), v, [0]*4, [0, 0, aligned-frames, 0], 0).result
    result = _permute(_dot(probs, v), 0, 2, 1, 3)
    return _add(x, projection(_reshape(result, 1, frames, width), "out"))
