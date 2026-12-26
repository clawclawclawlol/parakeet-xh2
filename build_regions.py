"""Export and compile a small search space of tinygrad graphs for the Pocket."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import time

import numpy as np
from tinygrad import Tensor, dtypes, nn
from parakeet_tinygrad.model import ConformerLayer, FeedForward, ParakeetConfig

from parakeet_tinygrad.weights import load_nemo
from xh2_backend.compiler import compile_graph
from xh2_backend.lowering import lower_graph


def region(name, weights, frames):
    x = Tensor.empty(1, frames, 1024, dtype=dtypes.half)
    inputs = [x]
    frozen = {}

    def parameter(key, dtype=np.float16):
        keys = [key] if isinstance(key, str) else key
        values = [weights["encoder.layers.0." + k].numpy().astype(dtype) for k in keys]
        data = values[0] if len(values) == 1 else np.concatenate(values)
        frozen[len(inputs)] = data
        weight = Tensor.empty(*data.shape, dtype=dtypes.half if dtype == np.float16 else dtypes.float)
        inputs.append(weight)
        return weight

    if name == "query":
        y = x @ parameter("self_attn.linear_q.weight").T
    elif name == "qkv":
        norm = nn.LayerNorm(1024)
        norm.weight = parameter("norm_self_att.weight", np.float32)
        norm.bias = parameter("norm_self_att.bias", np.float32)
        matrices = parameter([f"self_attn.linear_{key}.weight" for key in "qkv"])
        y = ConformerLayer._ln(norm, x) @ matrices.T
    elif name in ("ffn", "residual"):
        hidden = x
        if name == "residual":
            norm = nn.LayerNorm(1024)
            norm.weight = parameter("norm_feed_forward1.weight", np.float32)
            norm.bias = parameter("norm_feed_forward1.bias", np.float32)
            hidden = ConformerLayer._ln(norm, x)
        ffn = FeedForward(ParakeetConfig())
        ffn.linear1.weight = parameter("feed_forward1.linear1.weight")
        ffn.linear2.weight = parameter("feed_forward1.linear2.weight")
        y = ffn(hidden)
        if name == "residual":
            y = x + 0.5 * y
    elif name == "double":
        y = x + x
    elif name == "square":
        y = x * x
    elif name == "sum":
        y = x.sum(axis=-1, keepdim=True)
    else:
        raise ValueError(f"Unknown region {name}")
    return lower_graph(y, inputs), frozen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path(".cache/model/parakeet-tdt-0.6b-v3.nemo"))
    parser.add_argument("--output", type=Path, default=Path(".cache/regions"))
    parser.add_argument("--regions", nargs="+", default=["query", "ffn", "residual", "qkv", "double", "square", "sum"])
    parser.add_argument("--cores", nargs="+", type=int, choices=[1, 2], default=[1, 2])
    parser.add_argument("--frames", type=int, default=75)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    _, state, _ = load_nemo(args.checkpoint)
    for name in args.regions:
        graph, weights = region(name, state, args.frames)
        for cores in args.cores:
            key = f"{name}-{args.frames}x{cores}"
            print("Building", key, [n["op"] for n in graph["nodes"]], flush=True)
            start = time.perf_counter()
            artifact = compile_graph(graph, weights, args.output.parent / "hmcc-cache", ncore=cores)
            path = args.output / (key + ".hmm")
            shutil.copyfile(artifact, path)
            shutil.copyfile(artifact.with_name("ports.json"), path.with_suffix(".ports.json"))
            meta = dict(name=name, ncore=cores, frames=args.frames, graph=graph,
                        build_s=time.perf_counter() - start, artifact_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                        weights={i: hashlib.sha256(w.tobytes()).hexdigest() for i, w in weights.items()})
            path.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
            print("Built", path, flush=True)


if __name__ == "__main__":
    main()
