"""Compile the Parakeet TDT v3 predictor and joint network for XH2."""

import argparse
from pathlib import Path
import shutil
import sys

import numpy as np
from .compiler import _constant, _matmul
from mlir_hmcc.dialects import hmir
from tiiny_ir import BuildOptions, GraphBuilder, TensorSpec, block, build

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "upstream"))
from parakeet_tinygrad.weights import load_nemo


def _type(width, frames=1):
    return TensorSpec((1, frames, width)).ir_type()


def _add(a, b):
    return hmir.BinaryOp(a.type, a, b, binary_type=hmir.BinaryType.Add).result


def _mul(a, b):
    return hmir.BinaryOp(a.type, a, b, binary_type=hmir.BinaryType.Mul).result


def _activate(x, function):
    return hmir.UnaryOp(x.type, x, func=function).result


def _concat(*values):
    return hmir.ConcatOp(_type(sum(v.type.shape[-1] for v in values)), list(values), 2).result


def _slice(value, index):
    return hmir.SliceOp(_type(640), value, [0, 0, index * 640], [1, 1, (index + 1) * 640], [1, 1, 1]).result


def _linear(x, weight, bias):
    output = _type(weight.shape[0], x.type.shape[1])
    matrix = weight.T.astype(np.float16)
    projected = _matmul({"src": [0, 1]}, [x, _constant(matrix)], output, {1: matrix})
    return _add(projected, _constant(bias.reshape(1, 1, -1).astype(np.float16)))


def _compile(folder, name, shape, function, cores=1):
    builder = GraphBuilder({"input": TensorSpec(shape)})
    result = builder.call(function, *builder.inputs, outputs=1)
    artifact = build(builder.build(result), options=BuildOptions(ncore=cores, jobs=2),
                     cache_dir=folder / "decoder-cache")
    target = folder / f"decoder-{name}.hmm"
    shutil.copyfile(artifact.hmm, target)
    shutil.copyfile(artifact.hmm.parent / "ports.json", target.with_suffix(".ports.json"))
    print(f"Compiled {target}", flush=True)


def prediction(weights, x, state, offset=0):
    state_out = []
    for layer in range(2):
        h, c = _slice(state, offset + layer * 2), _slice(state, offset + 1 + layer * 2)
        prefix = "decoder.prediction.dec_rnn.lstm."
        wi, wh = (weights[f"{prefix}weight_{kind}_l{layer}"] for kind in ("ih", "hh"))
        bi, bh = (weights[f"{prefix}bias_{kind}_l{layer}"] for kind in ("ih", "hh"))
        gates = _linear(_concat(x, h), np.concatenate((wi, wh), axis=1), bi + bh)
        i, f, g, o = (_slice(gates, j) for j in range(4))
        sigmoid, tanh = hmir.UnaryFunc.Sigmoid, hmir.UnaryFunc.Tanh
        c = _add(_mul(_activate(f, sigmoid), c), _mul(_activate(i, sigmoid), _activate(g, tanh)))
        x = _mul(_activate(o, sigmoid), _activate(c, tanh))
        state_out.extend((x, c))
    projected = _linear(x, weights["joint.pred.weight"], weights["joint.pred.bias"])
    return projected, *state_out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / ".cache/full")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / ".cache/model/parakeet-tdt-0.6b-v3.nemo")
    parser.add_argument("--step-only", action="store_true", help="Build just the fused predictor and joint")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    _, state, _ = load_nemo(args.checkpoint)
    weights = {k: v.numpy() for k, v in state.items() if k.startswith(("joint.", "decoder."))}
    if not args.step_only:
        np.save(args.output / "decoder-embedding.npy", weights["decoder.prediction.embed.weight"].astype(np.float16))

    @block
    def encode(encoded):
        return _linear(encoded, weights["joint.enc.weight"], weights["joint.enc.bias"])

    @block
    def joint(inputs):
        x = _activate(_add(_slice(inputs, 0), _slice(inputs, 1)), hmir.UnaryFunc.ReLU)
        return _linear(x, weights["joint.joint_net.2.weight"], weights["joint.joint_net.2.bias"])

    def predict_input(inputs):
        return prediction(weights, _slice(inputs, 0), inputs, offset=1)

    @block
    def predict(inputs):
        return _concat(*predict_input(inputs))

    @block
    def step(inputs):
        # The final 640 channels hold the current projected encoder frame.
        projected, *states = predict_input(inputs)
        x = _activate(_add(_slice(inputs, 5), projected), hmir.UnaryFunc.ReLU)
        logits = _linear(x, weights["joint.joint_net.2.weight"], weights["joint.joint_net.2.bias"])
        return _concat(*states, logits)

    _compile(args.output, "step", (1, 1, 3840), step, cores=2)
    if args.step_only:
        return

    _compile(args.output, "joint", (1, 1, 1280), joint)
    _compile(args.output, "predict", (1, 1, 3200), predict)
    _compile(args.output, "encode", (1, 75, 1024), encode)


if __name__ == "__main__":
    main()
