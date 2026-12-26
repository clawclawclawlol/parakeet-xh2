"""Recognize static tinygrad expressions before kernel scheduling.

The graph is a JSON-compatible DAG. Its first nodes are the inputs in caller
order. A source index addresses an earlier node, including a shared input.
Weights and runtime values are supplied separately from this description.
"""

from collections.abc import Sequence

from tinygrad import Tensor, dtypes
from tinygrad.uop import Ops
from tinygrad.uop.ops import UOp


_DTYPES = {dtypes.half: "float16", dtypes.float: "float32"}


def _uop(value: Tensor | UOp) -> UOp:
    return value.uop if isinstance(value, Tensor) else value


def _dtype(value: UOp) -> str:
    if value.dtype not in _DTYPES:
        raise ValueError(f"Unsupported XH2 graph dtype {value.dtype} at {value.op}")
    return _DTYPES[value.dtype]


def _transpose_flag(value: UOp, inputs: set[UOp]) -> tuple[UOp, bool]:
    if value.op == Ops.PERMUTE and value not in inputs and value.src[0].transpose(-1, -2) is value:
        return value.src[0], True
    return value, False


def _matmul(result: UOp, reduction: UOp, inputs: set[UOp]):
    """Recover dot's operands and check the entire original expression by UOp identity."""
    if reduction.arg != (Ops.ADD, 1):
        return None
    front = reduction.src[0]
    if front.op != Ops.PERMUTE or front in inputs:
        return None
    product = front.src[0]
    if product.op == Ops.CAST and product not in inputs:
        product = product.src[0]
    if product.op != Ops.MUL or product in inputs:
        return None
    left, right = product.src
    if left.op != Ops.RESHAPE or right.op != Ops.PERMUTE or left in inputs or right in inputs:
        return None
    right_view = right.src[0]
    if right_view.op != Ops.RESHAPE or right_view in inputs:
        return None
    a, b = left.src[0], right_view.src[0]
    if a.ndim < 2 or b.ndim < 2 or a.dtype != b.dtype or a.shape[-1] != b.shape[-2]:
        return None
    # Identical shapes do not imply identical layouts or reduce axes. Rebuild
    # the candidate using the pinned tinygrad's own dot implementation.
    if left.shape != (*a.shape[:-1], 1, a.shape[-1]) or right_view.shape != (*b.shape[:-2], 1, *b.shape[-2:]):
        return None
    if right is not right_view.transpose(-1, -2):
        return None
    if (a @ b) is not result and a.dot(b, dtype=reduction.dtype) is not result:
        return None
    a, transpose_a = _transpose_flag(a, inputs)
    b, transpose_b = _transpose_flag(b, inputs)
    return "matmul", (a, b), {
        "transpose_a": transpose_a,
        "transpose_b": transpose_b,
        "acc_dtype": _dtype(reduction),
    }


def _reduction(result: UOp, inputs: set[UOp]):
    # Default half-precision sums promote to float32 and cast back.
    node = result.src[0] if result.op == Ops.CAST else result
    if node.op == Ops.RESHAPE and node not in inputs:
        node = node.src[0]
    if node.op != Ops.REDUCE or node in inputs:
        return None
    if match := _matmul(result, node, inputs):
        return match
    kind, count = node.arg
    if kind not in (Ops.ADD, Ops.MAX):
        return None
    source = node.src[0]
    axes = tuple(range(count))
    if source.op == Ops.PERMUTE and source not in inputs:
        axes = source.marg[:count]
        if source.marg[count:] == tuple(i for i in range(source.ndim) if i not in axes):
            source = source.src[0]
        else:
            axes = tuple(range(count))
    if source.op == Ops.CAST and source not in inputs and source.src[0].dtype == result.dtype:
        source = source.src[0]
    keepdims = result.ndim == source.ndim
    candidate = source.sum(axes, keepdims) if kind == Ops.ADD else source.max(axes, keepdims)
    if candidate is not result:
        return None
    return "sum" if kind == Ops.ADD else "max", (source,), {
        "axes": list(axes), "keepdims": keepdims, "acc_dtype": _dtype(node),
    }


def _follow(node: UOp, inputs: set[UOp], *steps: tuple[Ops, int]) -> UOp | None:
    """Extract a potential operand without crossing a declared input."""
    for op, index in steps:
        if node.op != op or node in inputs:
            return None
        node = node.src[index]
    return node


def _layernorm(result: UOp, inputs: set[UOp]):
    affine = result.src[0] if result.op == Ops.CAST else result
    normalized = _follow(affine, inputs, (Ops.ADD, 0), (Ops.MUL, 0))
    if normalized is None or normalized.op != Ops.MUL or normalized in inputs:
        return None
    weight, bias = affine.src[0].src[1], affine.src[1]
    source = _follow(normalized.src[0], inputs, (Ops.ADD, 0))
    epsilon = _follow(normalized.src[1], inputs, (Ops.RECIP, 0), (Ops.SQRT, 0), (Ops.ADD, 1))
    if source is None or source.ndim == 0 or source.dtype != dtypes.float:
        return None
    if epsilon is None or epsilon.op != Ops.CONST or epsilon in inputs:
        return None
    if weight.shape != source.shape[-1:] or bias.shape != weight.shape:
        return None
    eps = float(epsilon.val)
    candidate = source.layernorm(axis=-1, eps=eps) * weight + bias
    if candidate is not affine:
        return None
    if source.op == Ops.CAST and source not in inputs and source.src[0].dtype == result.dtype:
        source = source.src[0]
    return "layernorm", (source, weight, bias), {
        "axes": [source.ndim - 1], "acc_dtype": "float32", "eps": eps,
    }


def _operation(node: UOp, inputs: set[UOp]):
    if node.op in (Ops.ADD, Ops.CAST):
        if match := _layernorm(node, inputs):
            return match
    if node.op in (Ops.REDUCE, Ops.CAST, Ops.RESHAPE):
        if match := _reduction(node, inputs):
            return match
    if node.op == Ops.MUL and node.src[1].op == Ops.RECIP and node.src[1] not in inputs:
        if node.src[0].silu() is node:
            return "silu", (node.src[0],), {}
    if node.op == Ops.RECIP:
        source = _follow(node, inputs, (Ops.RECIP, 0), (Ops.ADD, 1), (Ops.EXP2, 0), (Ops.MUL, 0))
        if source is not None and source.sigmoid() is node:
            return "sigmoid", (source,), {}
    if node.op == Ops.WHERE and node.src[1].relu() is node:
        return "relu", (node.src[1],), {}
    if node.op in (Ops.ADD, Ops.MUL, Ops.CAST, Ops.RECIP, Ops.EXP2, Ops.SQRT):
        return node.op.name.lower(), node.src, {}
    if node.op in (Ops.RESHAPE, Ops.EXPAND, Ops.PERMUTE):
        attrs = {"order": list(node.marg)} if node.op == Ops.PERMUTE else {}
        return node.op.name.lower(), (node.src[0],), attrs
    raise ValueError(f"Unsupported XH2 graph op {node.op} at shape {node.shape}. Check the declared input boundaries.")


def lower_graph(output: Tensor | UOp, inputs: Sequence[Tensor | UOp]) -> dict:
    """Lower one lazy output, stopping at the given original, untransposed inputs."""
    sources = [_uop(value) for value in inputs]
    boundaries = set(sources)
    if len(boundaries) != len(sources):
        raise ValueError("Duplicate input. Supply a shared tensor once.")
    nodes = []
    ids = {}

    def visit(value: UOp, parent_dtype: str | None = None) -> int:
        weak = value.op == Ops.CONST and value.dtype in (dtypes.weakfloat, dtypes.weakint)
        dtype = parent_dtype if weak else _dtype(value)
        if dtype is None:
            raise ValueError("A weak scalar requires a typed consumer")
        key = (value, dtype)
        if key in ids:
            return ids[key]
        if any(type(size) is not int or size < 1 for size in value.shape):
            raise ValueError(f"Expected a positive static shape, got {value.shape}")
        if value in boundaries:
            op, operands, attrs = "input", (), {}
        elif value.op == Ops.CONST:
            op, operands, attrs = "const", (), {"value": float(value.val)}
        else:
            op, operands, attrs = _operation(value, boundaries)
            if operands != value.src:
                # A caller may bind an intermediate such as LayerNorm's mean.
                # Fusing past that boundary would silently ignore runtime data.
                region = value.toposort(gate=lambda node: node not in operands)
                if not boundaries.isdisjoint(region):
                    raise ValueError(f"{op} fusion crosses a declared input")
        src = [visit(operand, dtype) for operand in operands]
        ids[key] = len(nodes)
        nodes.append({"op": op, "shape": list(value.shape), "dtype": dtype, "src": src, **attrs})
        return ids[key]

    for value in sources:
        visit(value)
    output_index = visit(_uop(output))
    return {"nodes": nodes, "output": output_index}
