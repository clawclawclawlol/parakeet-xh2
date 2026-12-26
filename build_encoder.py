"""Compile all Parakeet v3 Conformer layers into a single XH2 device loop."""
import argparse
from dataclasses import make_dataclass
from pathlib import Path
import tempfile

import numpy as np
from tinygrad import Tensor, dtypes, nn
from parakeet_tinygrad.model import ConformerLayer, FeedForward, ParakeetConfig
from parakeet_tinygrad.weights import load_nemo
from xh2_backend import compiler as c
from xh2_backend.lowering import lower_graph
from xh2_backend.attention import attention
from xh2_backend.conformer_conv import conv
import tiiny_ir as tir

SHAPE = (1, 75, 1024)


def ffn_graph():
    """Trace the upstream pre-normalized FFN once, including its half residual."""
    x = Tensor.empty(*SHAPE, dtype=dtypes.half)
    norm, ffn = nn.LayerNorm(1024), FeedForward(ParakeetConfig())
    ffn.linear1.weight = Tensor.empty(4096, 1024, dtype=dtypes.half)
    ffn.linear2.weight = Tensor.empty(1024, 4096, dtype=dtypes.half)
    y = x + 0.5 * ffn(ConformerLayer._ln(norm, x))
    return lower_graph(y, [x, norm.weight, norm.bias, ffn.linear1.weight, ffn.linear2.weight])


def feed_forward(x, weights, index, graph):
    prefix = f"feed_forward{index}."
    names = ["norm_" + prefix + key for key in ("weight", "bias")]
    names += [prefix + f"linear{i}.weight" for i in (1, 2)]
    matrices = {i: weights[name].astype(np.float16) for i, name in enumerate(names, 1)}
    # _matmul materializes the two transposes in native RHS layout.
    values = [x, c._constant(matrices[1]), c._constant(matrices[2]), None, None]
    for node in graph["nodes"][len(values):]:
        values.append(c._emit(node, [values[i] for i in node["src"]], matrices))
    return values[graph["output"]]


def layer(x, weights, graph, valid):
    x = feed_forward(x, weights, 1, graph)
    x = attention(x, weights, SHAPE[1], valid)
    x = conv(x, weights, SHAPE[1], valid)
    x = feed_forward(x, weights, 2, graph)
    affine = [c._constant(weights["norm_out." + k].astype(np.float16)) for k in ("weight", "bias")]
    return c._layernorm({"axes": [2], "eps": 1e-5}, [x, *affine], x.type)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path(".cache/model/parakeet-tdt-0.6b-v3.nemo"))
    parser.add_argument("--output", type=Path, default=Path(".cache/full/encoder"))
    parser.add_argument("--layers", type=int, default=24, choices=range(1, 25))
    parser.add_argument("--valid", type=int, default=68)
    parser.add_argument("--cores", type=int, default=2)
    args = parser.parse_args()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    _, state, _ = load_nemo(args.checkpoint)
    graph = ffn_graph()

    def weights(i):
        prefix = f"encoder.layers.{i}."
        return {k[len(prefix):]: v.numpy() for k, v in state.items() if k.startswith(prefix)}

    sample = weights(0)
    # Capture post-folding weights in their actual consumer layouts. Masks and
    # scalar constants are shared across the loop, independent of layer index.
    def collect(w):
        arrays = []
        def record(data):
            arrays.append(data)
            # Trace types only. Serializing full weight literals here duplicates
            # every matrix in the temporary MLIR text.
            return tir.constant(f"sample{len(arrays)}", tir.TensorSpec(data.shape, data.dtype.name))
        @tir.block
        def trace(x):
            with c.bind_weights(record):
                return layer(x, w, graph, args.valid)
        tir.lower_program(tir.for_loop(trace, shape=SHAPE, capacity=1, steps=1))
        return arrays

    reference = collect(sample)
    specs = [tir.TensorSpec(a.shape, a.dtype.name) for a in reference]
    slots = [f"w{i}" for i in range(len(specs))]
    bundle = make_dataclass("LayerWeights", slots, frozen=True)
    bindings = tuple(bundle(*(tir.ConstantBinding(f"layer{i}.{name}", spec)
                              for name, spec in zip(slots, specs))) for i in range(args.layers))

    @tir.block
    def conformer(x, params):
        names = iter(slots)
        def resolve(data):
            value = getattr(params, next(names))
            if value.type != tir.TensorSpec(data.shape, data.dtype.name).ir_type():
                raise ValueError("Layer slot type changed")
            return value
        with c.bind_weights(resolve):
            result = layer(x, sample, graph, args.valid)
        if next(names, None) is not None:
            raise ValueError("Missing weight in layer")
        return result

    program = tir.for_loop(conformer, shape=SHAPE, capacity=args.layers, steps=args.layers, constants=bindings)
    print("Compiling device loop", args.layers, len(slots), "slots per layer")
    options = tir.BuildOptions(ncore=args.cores, jobs=2)
    compiled = tir.prepare(program, name="encoder", compile_weights=bundle(*reference),
                           options=options, cache_dir=".cache/encoder-cache")
    print("Packing", len(compiled.weight_requirements), "weight records")
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        for i in range(args.layers):
            arrays = reference if i == 0 else collect(weights(i))
            for data, spec, name in zip(arrays, specs, slots, strict=True):
                if data.shape != spec.shape or data.dtype != spec.dtype:
                    raise ValueError(f"Bad weight at layer {i} slot {name}")
                key = c.hmir.make_constant_from_file_source_key(f"layer{i}.{name}")
                np.save(Path(tmp) / f"{key}.npy", data)
            print("Staged layer", i)
        tir.export_package((compiled,), Path(tmp), args.output, jobs=2)
    print("Ready", args.output)


if __name__ == "__main__":
    main()
