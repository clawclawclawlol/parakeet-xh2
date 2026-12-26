"""Compile a static tinygrad region into a single XH2 program on the build host."""

from pathlib import Path
from contextlib import contextmanager
from contextvars import ContextVar

import numpy as np
import tiiny_export_env  # Registers the wheel's MLIR dialects and HMCC toolchain.
from mlir_hmcc import ir
from mlir_hmcc.dialects import hmcc, hmir, xh2
from tiiny_ir import BuildOptions, GraphBuilder, TensorSpec, block, build


_binding = ContextVar("xh2_layer_weights", default=None)


@contextmanager
def bind_weights(handler):
    """Provide per-layer parameter values during a Conformer loop trace."""
    token = _binding.set(handler)
    try:
        yield
    finally:
        _binding.reset(token)


def _constant(array):
    data = np.ascontiguousarray(array)
    handler = _binding.get()
    if handler is not None and data.size >= 1024:
        return handler(data)
    return _embedded(data)


def _embedded(data):
    tensor_type = TensorSpec(data.shape, data.dtype.name).ir_type()
    values = ir.DenseElementsAttr.get(data, type=tensor_type)
    return hmir.ConstantOp(tensor_type, values).result


def _transpose(value):
    shape = list(value.type.shape)
    order = list(range(len(shape)))
    order[-2], order[-1] = order[-1], order[-2]
    output = ir.RankedTensorType.get([shape[i] for i in order], value.type.element_type)
    return hmir.PermuteOp(output, value, order).result


def _matmul(node, inputs, output, weights):
    left, right = inputs
    weight_index = node["src"][1]
    if node.get("transpose_a"):
        left = _transpose(left)
    if node.get("transpose_b"):
        if weight_index in weights:
            right = _constant(weights[weight_index].swapaxes(-1, -2))
        else:
            right = _transpose(right)

    if any(t.element_type != ir.F16Type.get() for t in (left.type, right.type, output)):
        raise ValueError("Packed XH2 matrix multiplication requires FP16 tensors")
    if left.type.shape[-1] != right.type.shape[-2] or left.type.shape[-1] % 64:
        raise ValueError("Packed XH2 matrix multiplication requires a common inner dimension divisible by 64")

    bfp = ir.Attribute.parse("#hmcc<bfp g32e8>")
    encoding = ir.Attribute.parse("#hmcc<ti pack=g32e8>")

    def pack(value, axis):
        packed = ir.RankedTensorType.get(value.type.shape, ir.IntegerType.get_signed(16), encoding)
        return xh2.BfpCastOp(packed, value, bfp, axis=axis).result

    if weight_index in weights and len(right.type.shape) == 2:
        return xh2.LinearOp(output, pack(left, -1), pack(right, -2), bfp=bfp).result
    return xh2.MatmulOp(output, pack(left, -1), pack(right, -2), bfp=bfp).result


_BINARY = {"add": hmir.BinaryType.Add, "mul": hmir.BinaryType.Mul}
_UNARY = {
    "silu": hmir.UnaryFunc.SiLU,
    "relu": hmir.UnaryFunc.ReLU,
    "sigmoid": hmir.UnaryFunc.Sigmoid,
    "sqrt": hmir.UnaryFunc.Sqrt,
    "recip": hmir.UnaryFunc.Reciprocal,
}
_REDUCE = {"sum": hmcc.ReduceType.Sum, "max": hmcc.ReduceType.Max}


def _left_pad_rank(value, rank):
    """HMIR broadcast operands must have equal rank."""
    original = value.type.shape
    if len(original) == rank:
        return value
    padded = [1] * (rank - len(original)) + list(original)
    tensor_type = ir.RankedTensorType.get(padded, value.type.element_type)
    return hmir.ReshapeOp(tensor_type, value, padded).result


def _layernorm(node, inputs, output):
    """XH2 norm accumulates in FP32 but only accepts FP16 affine parameters."""
    x, weight, bias = inputs
    fp16 = ir.F16Type.get()
    if x.type.element_type != fp16 or output.element_type != fp16:
        raise ValueError("XH2 LayerNorm needs FP16 input and output with FP32 internal normalization")

    def affine(value):
        if value.type.element_type != fp16:
            fp16_type = ir.RankedTensorType.get(value.type.shape, fp16)
            value = hmir.CastOp(fp16_type, value).result
        return _left_pad_rank(value, len(output.shape))

    return xh2.NormOp(
        output, x, affine(weight), affine(bias), node["axes"], xh2.NormMidSumType.Fp32,
        eps=node["eps"], force_fp32=1,
    ).result


def _emit(node, inputs, weights):
    op = node["op"]
    shape = tuple(node["shape"]) or (1,)
    output = TensorSpec(shape, node["dtype"]).ir_type()
    if op == "const":
        return _constant(np.full(shape, node["value"], dtype=node["dtype"]))
    if op == "matmul":
        return _matmul(node, inputs, output, weights)
    if op == "layernorm":
        return _layernorm(node, inputs, output)
    if op in _BINARY:
        lhs, rhs = (_left_pad_rank(value, len(shape)) for value in inputs)
        return hmir.BinaryOp(output, lhs, rhs, binary_type=_BINARY[op]).result
    if op in _UNARY:
        return hmir.UnaryOp(output, inputs[0], func=_UNARY[op]).result
    if op in _REDUCE:
        if node["shape"]:
            return xh2.ReduceOp(output, inputs[0], node["axes"], _REDUCE[op], keep_dim=node["keepdims"]).result
        # The runtime ABI requires at least one physical dimension for a scalar.
        kept = ir.RankedTensorType.get([1] * len(inputs[0].type.shape), output.element_type)
        scalar = xh2.ReduceOp(kept, inputs[0], node["axes"], _REDUCE[op], keep_dim=True).result
        return hmir.ReshapeOp(output, scalar, shape).result
    if op == "cast":
        return hmir.CastOp(output, inputs[0]).result
    if op == "reshape":
        return hmir.ReshapeOp(output, inputs[0], shape).result
    if op == "expand":
        value = _left_pad_rank(inputs[0], len(shape))
        repeats = [new // old for new, old in zip(shape, value.type.shape, strict=True)]
        return hmir.TileOp(output, value, repeats).result
    if op == "permute":
        return hmir.PermuteOp(output, inputs[0], node["order"]).result
    raise NotImplementedError(f"Unsupported XH2 operation: {op}")


def build_program(graph: dict, weights: dict[int, np.ndarray]):
    """Bind immutable input slots and retain remaining runtime ports in input order."""
    nodes = graph["nodes"]
    ports = {}
    for i, node in enumerate(nodes):
        if node["op"] != "input":
            continue
        spec = TensorSpec(tuple(node["shape"]), node["dtype"])
        if i in weights:
            array = weights[i]
            if array.shape != spec.shape or array.dtype != np.dtype(spec.dtype):
                raise ValueError(f"Weight {i} must have shape {spec.shape} and dtype {spec.dtype}")
        else:
            ports[i] = spec
    if any(i < 0 or i >= len(nodes) or nodes[i]["op"] != "input" for i in weights):
        raise ValueError("Each weight must bind a graph input")
    if not ports:
        raise ValueError("At least one runtime input is required")

    @block
    def region(*args):
        values = dict(zip(ports, args, strict=True))
        for i, node in enumerate(nodes):
            if i in weights:
                values[i] = _constant(weights[i])
            elif i not in ports:
                values[i] = _emit(node, [values[source] for source in node["src"]], weights)
        return values[graph["output"]]

    builder = GraphBuilder({f"input_{i}": spec for i, spec in ports.items()})
    result = builder.call(region, *builder.inputs, outputs=1)
    return builder.build(result)


def compile_graph(graph: dict, weights: dict[int, np.ndarray], output_dir: Path, *, ncore: int = 1) -> Path:
    """Return the cache-keyed .hmm alongside its ports.json, preserving other candidates."""
    if ncore not in (1, 2):
        raise ValueError("XH2 supports one or two cores")
    program = build_program(graph, weights)
    options = BuildOptions(ncore=ncore, jobs=2)
    return build(program, options=options, cache_dir=Path(output_dir)).hmm
