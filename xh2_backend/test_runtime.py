"""Host tests for XH2 buffer ownership and timing without a device driver."""

import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from xh2_backend.runtime import XH2Program, _input_ports


class DeviceTensor:
    def __init__(self, name):
        self.info = SimpleNamespace(name=name, shape=(2,), dtype="float16", mem_size=4, format=0, contiguous=True)
        self.data = np.zeros(2, dtype=np.float16)

    def numpy(self):
        return self.data.copy()


class TestRuntime(unittest.TestCase):
    def program(self):
        source, target = DeviceTensor("input"), DeviceTensor("output")
        model = SimpleNamespace(source=source, closed=False, syncs=0)
        model.get_num_inputs = model.get_num_outputs = lambda: 1
        model.get_input_info = lambda index: source.info
        model.get_output_info = lambda index: target.info
        model.get_dev_input = lambda name: source
        model.get_dev_output = lambda name: target
        model.set_input = lambda name, array: np.copyto(model.source.data, array)
        model.set_dev_input = lambda name, value: setattr(model, "source", value)
        model.run = lambda: np.multiply(model.source.data, 2, out=target.data)
        model.sync = lambda: setattr(model, "syncs", model.syncs + 1)
        model.close = lambda: setattr(model, "closed", True)
        runtime = SimpleNamespace(is_device_present=lambda: True, DeviceTensor=DeviceTensor, load=lambda path: model)
        with patch.dict("sys.modules", tiiny_runtime=runtime):
            return XH2Program("test.hmm"), model

    def test_scratch_sidecar(self):
        ports = [SimpleNamespace(name="arg0", shape=(1, 128)), SimpleNamespace(name="arg1", shape=(6144,))]
        model = SimpleNamespace(get_input_info=ports.__getitem__, get_num_inputs=lambda: 2)
        metadata = {"inputs": ["arg0", "arg1"], "scratch_shape": [6144]}
        with patch.object(Path, "exists", return_value=True), patch.object(Path, "read_text", return_value=json.dumps(metadata)):
            self.assertEqual(_input_ports(model, Path("output.hmm"), None), (ports[0],))
            ports[-1].shape = (1024,)
            with self.assertRaises(ValueError):
                _input_ports(model, Path("output.hmm"), None)

    def test_device_input_does_not_alias_next_host_upload(self):
        producer, _ = self.program()
        consumer, model = self.program()
        x = np.array([3, -1], dtype=np.float16)
        with producer, consumer:
            producer.set_inputs(x)
            producer.dispatch()
            consumer.set_inputs(*producer.device_outputs())
            self.assertIs(model.source, producer.device_outputs()[0])
            consumer.dispatch()
            np.testing.assert_array_equal(consumer.outputs()[0], 4 * x)
            np.testing.assert_array_equal(consumer.run(x)[0], 2 * x)
            np.testing.assert_array_equal(producer.outputs()[0], 2 * x)
        self.assertTrue(model.closed)
        with self.assertRaises(RuntimeError):
            consumer.dispatch()

    def test_validate_before_binding_and_time_every_dispatch(self):
        graph, model = self.program()
        with graph:
            with self.assertRaises(RuntimeError):
                graph.dispatch()
            with self.assertRaises(ValueError):
                graph.set_inputs(np.ones(2, np.float32))
            with self.assertRaises(ValueError):
                graph.set_inputs(np.ones((1, 2), np.float16))
            device = DeviceTensor("other")
            device.info.contiguous = False
            with self.assertRaises(ValueError):
                graph.set_inputs(device)
            graph.set_inputs(np.arange(2, dtype=np.float16))
            stats = graph.benchmark(warmup=2, runs=3)
            self.assertEqual(model.syncs, 5)
            self.assertEqual(len(stats["measured_ms"]), 3)
            self.assertEqual(stats["p95_ms"], max(stats["measured_ms"]))
            self.assertEqual(stats["first_run_ms"], stats["warmup_ms"][0])
            json.dumps(stats, allow_nan=False)
