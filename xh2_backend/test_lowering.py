"""Regression cases for tinygrad graph recognition. No XH2 runtime required."""

import json
import unittest

from tinygrad import Tensor, dtypes, nn

from xh2_backend.lowering import lower_graph


def half(*shape):
    return Tensor.empty(*shape, dtype=dtypes.half, device="CPU")


class LoweringTests(unittest.TestCase):
    def test_projection_layouts(self):
        for shape in [(64, 1024), (1, 64, 1024), (1, 75, 1024)]:
            x, weight = half(*shape), half(1024, 1024)
            for transposed in (False, True):
                with self.subTest(shape=shape, transposed=transposed):
                    output = x @ (weight.T if transposed else weight)
                    graph = lower_graph(output.uop, [x.uop, weight.uop])
                    self.assertEqual(graph["nodes"][graph["output"]], {
                        "op": "matmul", "shape": list(shape), "dtype": "float16", "src": [0, 1],
                        "transpose_a": False, "transpose_b": transposed, "acc_dtype": "float32",
                    })

    def test_batched_matmul_and_bias(self):
        x, weight, bias = half(2, 8, 4), half(2, 7, 8), half(7)
        y = x.transpose(-2, -1) @ weight.transpose(-2, -1) + bias
        nodes = lower_graph(y, [x, weight, bias])["nodes"]
        self.assertEqual([node["op"] for node in nodes[3:]], ["matmul", "add"])
        self.assertTrue(nodes[3]["transpose_a"] and nodes[3]["transpose_b"])
        self.assertEqual(nodes[4]["src"], [3, 2])
        self.assertEqual(nodes[4]["shape"], [2, 4, 7])

    def test_wrong_axis_is_not_matmul(self):
        x, weight = half(4, 8), half(8, 8)
        product = x.reshape(4, 1, 8) * weight.reshape(1, 8, 8).transpose(-1, -2)
        nodes = lower_graph(product.sum(-2), [x, weight])["nodes"]
        self.assertNotIn("matmul", [node["op"] for node in nodes])
        self.assertEqual(nodes[-1]["op"], "sum")
        self.assertEqual(nodes[-1]["axes"], [1])

    def test_layernorm_and_feed_forward(self):
        x = half(1, 75, 1024)
        weight1, weight2 = half(4096, 1024), half(1024, 4096)
        norm = nn.LayerNorm(1024, eps=1e-4)
        hidden = norm(x.float()).half()
        result = x + 0.5 * ((hidden @ weight1.T).silu() @ weight2.T)
        graph = lower_graph(result, [x, norm.weight, norm.bias, weight1, weight2])
        nodes = json.loads(json.dumps(graph))["nodes"]
        self.assertEqual([node["op"] for node in nodes[5:] if node["op"] != "const"],
                         ["layernorm", "matmul", "silu", "matmul", "mul", "add"])
        self.assertEqual(next(node for node in nodes if node["op"] == "layernorm"), {
            "op": "layernorm", "shape": [1, 75, 1024], "dtype": "float16", "src": [0, 1, 2],
            "axes": [2], "acc_dtype": "float32", "eps": 1e-4,
        })
        self.assertEqual(nodes[-1]["src"][0], 0)

    def test_reductions_and_activations(self):
        x = half(4, 8, 16)
        for output, op, axes in [(x.sum((1, 2), keepdim=True), "sum", [1, 2]),
                                 (x.max(0, keepdim=True), "max", [0])]:
            result = lower_graph(output, [x])["nodes"][-1]
            self.assertEqual((result["op"], result["axes"], result["keepdims"]), (op, axes, True))
        for op in ("silu", "relu", "sigmoid"):
            self.assertEqual(lower_graph(getattr(x, op)(), [x])["nodes"][-1]["op"], op)

    def test_layernorm_cannot_hide_a_bound_mean(self):
        x = half(1, 64, 1024)
        norm = nn.LayerNorm(1024)
        mean = x.float().mean(-1, keepdim=True)
        with self.assertRaisesRegex(ValueError, "fusion crosses"):
            lower_graph(norm(x.float()).half(), [x, mean, norm.weight, norm.bias])

    def test_input_boundaries(self):
        x, weight = half(4, 16), half(8, 16)
        transposed = weight.T
        result = lower_graph(x @ transposed, [x, transposed])["nodes"][-1]
        self.assertFalse(result["transpose_b"])
        with self.assertRaisesRegex(ValueError, "Duplicate input"):
            lower_graph(x + x, [x, x])
        with self.assertRaisesRegex(ValueError, "Unsupported"):
            lower_graph(x @ transposed, [x])


if __name__ == "__main__":
    unittest.main()
