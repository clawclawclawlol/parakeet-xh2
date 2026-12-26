"""Check compiler boundary cases with the SDK's in-memory MLIR verifier."""

import importlib.util
import unittest

import numpy as np
from tinygrad import Tensor, dtypes

from xh2_backend.lowering import lower_graph

HAS_COMPILER = importlib.util.find_spec("tiiny_export_env") is not None
if HAS_COMPILER:
    from xh2_backend.compiler import build_program, compile_graph
    from tiiny_ir import lower_program


@unittest.skipUnless(HAS_COMPILER, "requires host XH2 compiler SDK")
class TestCompiler(unittest.TestCase):
    def verify(self, output, inputs, weights):
        graph = lower_graph(output, inputs)
        lowered = lower_program(build_program(graph, weights))
        return "\n".join(block.mlir for block in lowered.blocks)

    def test_projection_with_transposed_weight_and_broadcast(self):
        x = Tensor.empty(1, 75, 64, dtype=dtypes.half, device="CPU")
        w = Tensor.empty(128, 64, dtype=dtypes.half, device="CPU")
        b = Tensor.empty(128, dtype=dtypes.half, device="CPU")
        arrays = {1: np.ones(w.shape, np.float16), 2: np.zeros(b.shape, np.float16)}
        mlir = self.verify(0.5 * (x @ w.T + b).silu(), [x, w, b], arrays)
        self.assertIn("xh2.linear", mlir)
        self.assertIn("tensor<1x75x128xf16>", mlir)
        with self.assertRaisesRegex(ValueError, "Weight 1"):
            build_program(lower_graph(x @ w.T, [x, w]), {1: arrays[1].T})

    def test_layernorm_accumulation(self):
        x = Tensor.empty(1, 75, 64, dtype=dtypes.half, device="CPU")
        weight = Tensor.empty(64, dtype=dtypes.float, device="CPU")
        bias = Tensor.empty(64, dtype=dtypes.float, device="CPU")
        output = (x.float().layernorm(axis=-1, eps=1e-5) * weight + bias).half()
        mlir = self.verify(output, [x, weight, bias], {1: np.ones(64, np.float32), 2: np.zeros(64, np.float32)})
        self.assertIn("xh2.norm", mlir)
        self.assertIn("force_fp32 = 1", mlir)
        self.assertIn("mid_sum_type fp32", mlir)

    def test_runtime_inputs_and_reduction(self):
        x = Tensor.empty(4, 64, dtype=dtypes.half, device="CPU")
        y = Tensor.empty(4, 64, dtype=dtypes.half, device="CPU")
        out = ((x + y) * y).sum(axis=-1, keepdim=True)
        self.assertIn("xh2.reduce", self.verify(out, [x, y], {}))
        self.assertIn("xh2.reduce", self.verify(x.sum(), [x], {}))

    def test_reject_invalid_core_count_before_build(self):
        with self.assertRaisesRegex(ValueError, "cores"):
            compile_graph({}, {}, None, ncore=3)
