#!/usr/bin/env python3
"""Compile an XH2 FP16 projection with Parakeet's 1024-wide encoder dimensions."""

import argparse
from pathlib import Path
import shutil

import numpy as np
import tiiny_export_env  # Registers the wheel's compiler and Python frontend.
from mlir_hmcc import ir
from mlir_hmcc.dialects import hmir, xh2
from tiiny_ir import BuildOptions, block, build, sequence

FRAMES, WIDTH = 64, 1024


def linear(hidden, weights):
    bfp = ir.Attribute.parse("#hmcc<bfp g32e8>")
    encoding = ir.Attribute.parse("#hmcc<ti pack=g32e8>")

    def pack(value, axis):
        packed = ir.RankedTensorType.get(value.type.shape, ir.IntegerType.get_signed(16), encoding)
        return xh2.BfpCastOp(packed, value, bfp, axis=axis).result

    return xh2.LinearOp(
        output=hidden.type, input=pack(hidden, -1), weight=pack(weights, -2), bfp=bfp,
    ).result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(".cache/xh2-projection"))
    parser.add_argument("--weights", type=Path, help="FP16 weight matrix stored in [input, output] order")
    args = parser.parse_args()
    matrix = None if args.weights is None else np.ascontiguousarray(np.load(args.weights), dtype=np.float16)
    if matrix is not None and matrix.shape != (WIDTH, WIDTH):
        parser.error(f"expected weights of shape {(WIDTH, WIDTH)}, got {matrix.shape}")

    @block
    def projection(hidden):
        fp16 = ir.F16Type.get()
        weight_type = ir.RankedTensorType.get((WIDTH, WIDTH), fp16)
        values = (ir.DenseElementsAttr.get_splat(weight_type, ir.FloatAttr.get(fp16, 1 / WIDTH))
                  if matrix is None else ir.DenseElementsAttr.get(matrix, type=weight_type))
        return linear(hidden, hmir.ConstantOp(weight_type, values).result)
    args.output.mkdir(parents=True, exist_ok=True)
    program = sequence(projection, shape=(1, FRAMES, WIDTH))
    artifact = build(program, options=BuildOptions(ncore=1, jobs=2), cache_dir=args.output / "build-cache")
    path = args.output / "encoder-projection.hmm"
    shutil.copyfile(artifact.hmm, path)
    print(f"Compiled {path} ({path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
