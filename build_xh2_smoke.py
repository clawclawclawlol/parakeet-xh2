#!/usr/bin/env python3
"""Lower a two-operation tinygrad tensor graph into a standalone XH2 graph."""

import argparse
from pathlib import Path
import shutil

import tiiny_export_env  # Registers the wheel's compiler and Python frontend.
from tiiny_ir import BuildOptions, add, block, build, sequence
from tinygrad import Tensor, dtypes
from tinygrad.uop import Ops


@block
def twice(tensor):
    return add(tensor, tensor)


def lower_doubling_chain(source, result):
    """Lower a single FP16 input and a chain of same-shape self-adds."""
    if source.dtype != dtypes.float16:
        raise ValueError("The smoke test supports FP16 input only")
    node = result.uop
    stages = []
    while node is not source.uop:
        if node.op is not Ops.ADD or node.src[0] is not node.src[1]:
            raise ValueError(f"Unsupported operation in doubling chain: {node.op}")
        stages.append(twice)
        node = node.src[0]
    if not stages:
        raise ValueError("The doubling chain must contain at least one operation")
    return sequence(*stages, shape=source.shape)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(".cache/xh2-smoke"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    source = Tensor.empty(1, 128, dtype=dtypes.float16, device="CPU")
    doubled = source + source
    program = lower_doubling_chain(source, doubled + doubled)
    artifact = build(program, options=BuildOptions(ncore=1, jobs=2), cache_dir=args.output / "build-cache")
    path = args.output / "double-twice.hmm"
    shutil.copyfile(artifact.hmm, path)
    print(f"Compiled {path} ({path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
