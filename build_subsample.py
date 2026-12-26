"""Lower Parakeet's complete strided convolution frontend into an XH2 program."""
from pathlib import Path
import shutil

import numpy as np
from parakeet_tinygrad.weights import load_nemo
from xh2_backend.compiler import _constant, _matmul, hmir, ir, xh2
from xh2_backend.attention import _fp16, _permute, _reshape
import tiiny_ir as tir


def subsample(mel, weights):
    def weight(index, key="weight"):
        return weights[f"conv.{index}.{key}"].astype(np.float16)

    def projection(x, w, b):
        shape = [*x.type.shape[:-1], len(b)]
        matrix = w.reshape(len(b), -1).T.astype(np.float16)
        y = _matmul({"src": [0, 1]}, [x, _constant(matrix)], _fp16(shape), {1: matrix})
        bias = b.reshape([1] * (len(shape) - 1) + [-1]).astype(np.float16)
        return hmir.BinaryOp(y.type, y, _constant(bias), hmir.BinaryType.Add).result

    def relu(x):
        return hmir.UnaryOp(x.type, x, func=hmir.UnaryFunc.ReLU).result

    pad = ir.DenseI64ArrayAttr.get([1, 1])
    stride = ir.DenseI64ArrayAttr.get([2, 2])
    x = _reshape(mel, 1, 600, 128, 1)
    w = _constant(weight(0).transpose(2, 3, 1, 0))
    x = xh2.Conv2dOp(_fp16([1, 300, 64, 256]), x, w, _constant(weight(0, "bias")),
                     stride, pad, pad, groups=1).result
    x = _reshape(relu(x), 300, 64, 256)
    for i, t, f in ((2, 150, 32), (5, 75, 16)):
        w = _constant(weight(i)[:, 0].transpose(1, 2, 0))
        x = xh2.DepthwiseConvOp(_fp16([t, f, 256]), x, w, stride, pad, pad,
                                bias=_constant(weight(i, "bias"))).result
        x = relu(projection(x, weight(i + 1), weight(i + 1, "bias")))
    x = _reshape(_permute(x, 0, 2, 1), 1, 75, 4096)
    return projection(x, weights["out.weight"], weights["out.bias"])


if __name__ == "__main__":
    out = Path(".cache/full")
    out.mkdir(exist_ok=True, parents=True)
    _, state, _ = load_nemo(".cache/model/parakeet-tdt-0.6b-v3.nemo")
    prefix = "encoder.pre_encode."
    weights = {k[len(prefix):]: v.numpy() for k, v in state.items() if k.startswith(prefix)}

    @tir.block
    def frontend(x):
        return subsample(x, weights)

    builder = tir.GraphBuilder({"mel": tir.TensorSpec((1, 600, 128))})
    program = builder.build(builder.call(frontend, *builder.inputs))
    artifact = tir.build(program, options=tir.BuildOptions(ncore=2, jobs=2), cache_dir=".cache/subsample-cache")
    shutil.copyfile(artifact.hmm, out / "subsample.hmm")
    shutil.copyfile(artifact.hmm.with_name("ports.json"), out / "subsample.ports.json")
    print("Built subsampling")
