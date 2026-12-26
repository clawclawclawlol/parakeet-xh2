#!/usr/bin/env python3
"""Verify a compiled graph through Tiiny's direct XH2 runtime."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import tiiny_runtime


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact", type=Path)
    projection = parser.add_mutually_exclusive_group()
    projection.add_argument("--projection", action="store_true", help="Check the projection with uniform weights")
    projection.add_argument("--projection-weights", type=Path, help="Check the projection with an FP16 weight matrix")
    args = parser.parse_args()
    if not tiiny_runtime.is_device_present():
        raise SystemExit("The default XH2 device is unavailable")
    model = tiiny_runtime.load(str(args.artifact))
    try:
        input_name, output_name = model.get_input_name(0), model.get_output_name(0)
        shape = tuple(model.get_input_info(input_name).shape)
        if args.projection_weights:
            weights = np.load(args.projection_weights).astype(np.float32)
            data = np.random.default_rng(42).standard_normal(shape).astype(np.float16)
            expected = (data.astype(np.float32) @ weights).astype(np.float16)
        elif args.projection:
            if shape != (1, 64, 1024):
                raise ValueError(f"Unexpected encoder projection shape: {shape}")
            row = np.arange(shape[1], dtype=np.float16)[None, :, None] / 64
            column = np.tile(np.array([-0.25, 0.25], dtype=np.float16), shape[2] // 2)
            data = row + column
            expected = np.broadcast_to(row, shape)
        else:
            data = (np.arange(np.prod(shape), dtype=np.float16) / 8).reshape(shape)
            expected = data * 4
        model.set_input(input_name, data)
        model.run()
        model.sync()
        output = model.get_output(output_name).numpy()
        if args.projection_weights:
            if output.shape != expected.shape:
                raise ValueError(f"Expected output shape {expected.shape}, got {output.shape}")
            difference = output.astype(np.float32) - expected.astype(np.float32)
            relative_rmse = np.linalg.norm(difference) / np.linalg.norm(expected.astype(np.float32))
            if not relative_rmse < 0.01:
                raise ValueError(f"Projection relative RMSE exceeds 1%: {relative_rmse}")
            accuracy = {"relative_rmse": float(relative_rmse), "max_absolute_error": float(np.max(np.abs(difference)))}
        else:
            np.testing.assert_array_equal(output, expected)
            accuracy = {}
        start = time.perf_counter()
        for _ in range(10):
            model.run()
            model.sync()
        print(json.dumps({
            "device": "XH2:0", "shape": shape, "verified": True,
            "mean_resident_input_run_ms": (time.perf_counter() - start) * 100,
            **accuracy,
        }, indent=2))
    finally:
        model.close()


if __name__ == "__main__":
    main()
