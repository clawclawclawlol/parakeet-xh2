"""Reusable, synchronous XH2 program execution with tiiny-runtime-base 0.2.0."""

from __future__ import annotations

import json
import math
from pathlib import Path
import statistics
from threading import RLock
from time import perf_counter_ns

import numpy as np


def _input_ports(model, path: Path, input_count: int | None):
    """HMCC's cpp-v2 schedule exposes private scratch as its final model input."""
    ports = tuple(model.get_input_info(i) for i in range(model.get_num_inputs()))
    sidecar = path.with_suffix(".ports.json")
    if not sidecar.exists():
        sidecar = path.with_name("ports.json")
    if not sidecar.exists() and path.name.endswith("_graph.strip.hmm"):
        sidecar = path.parent / "ports" / (path.name.removesuffix("_graph.strip.hmm") + ".json")
    if sidecar.exists():
        manifest = json.loads(sidecar.read_text())
        if [port.name for port in ports] != manifest["inputs"]:
            raise ValueError(f"{sidecar}: input names do not match {path}")
        if manifest.get("scratch_shape"):
            if not ports or tuple(ports[-1].shape) != tuple(manifest["scratch_shape"]):
                raise ValueError(f"{sidecar}: scratch shape does not match {path}")
            ports = ports[:-1]
    elif input_count == len(ports) - 1:
        # Standalone .hmm copied without ports.json. The caller must know
        # that the final buffer is scratch before requesting this override.
        ports = ports[:-1]
    if input_count is not None and input_count != len(ports):
        raise ValueError(f"Expected {input_count} public inputs, found {len(ports)}")
    return ports


class XH2Program:
    """Own one compiled .hmm and its I/O buffers on the Pocket's default XH2.

    Use run() for atomic host calls. For explicit chains, serialize access to
    both programs until the consumer finishes reading the producer's output.
    """

    def __init__(self, path: str | Path, *, input_count: int | None = None):
        import tiiny_runtime

        if not tiiny_runtime.is_device_present():
            raise RuntimeError("The default XH2 device is unavailable")
        self._lock = RLock()
        self._device_tensor = tiiny_runtime.DeviceTensor
        start = perf_counter_ns()
        self._manager = None
        if Path(path).name.endswith("_graph.strip.hmm"):
            self._manager = tiiny_runtime.WeightManager()
            try:
                package = tiiny_runtime.WeightPackage(str(Path(path).with_name("weights.bin.json")))
                try:
                    package.install(self._manager)
                finally:
                    package.close()
                model = tiiny_runtime.load(str(path), tiiny_runtime.Option(self._manager))
            except BaseException:
                self._manager.close()
                raise
        else:
            model = tiiny_runtime.load(str(path))
        try:
            self.input_info = _input_ports(model, Path(path), input_count)
            self.output_info = tuple(model.get_output_info(i) for i in range(model.get_num_outputs()))
            # Remember private input buffers so a host upload after a device
            # binding cannot overwrite the previous producer's live output.
            self._private_inputs = tuple(model.get_dev_input(p.name) for p in self.input_info)
            self._outputs = tuple(model.get_dev_output(p.name) for p in self.output_info)
        except BaseException:
            model.close()
            if self._manager is not None:
                self._manager.close()
            raise
        self.load_ms = (perf_counter_ns() - start) / 1e6
        self._model = model
        self._aliased = set()
        self._ready = not self.input_info
        self._complete = False
        self.input_ms = self.dispatch_ms = self.output_ms = None

    def _ensure_open(self):
        if self._model is None:
            raise RuntimeError("XH2 program is closed")

    def __enter__(self):
        self._ensure_open()
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        with self._lock:
            if self._model is not None:
                self._private_inputs = self._outputs = ()
                self._model.close()
                self._model = None
                if self._manager is not None:
                    self._manager.close()
                    self._manager = None

    def _validate_input(self, port, value):
        if isinstance(value, self._device_tensor):
            if any(value is output for output in self._outputs):
                raise ValueError(f"{port.name}: cannot alias this program's output as an input")
            source = value.info
            # set_dev_input only checks byte capacity. The direct binding does
            # not expose strides or block shapes for noncontiguous tensors.
            if not (source.contiguous and port.contiguous and source.format == port.format
                    and source.mem_size == port.mem_size):
                raise ValueError(f"{port.name}: incompatible or noncontiguous device layout")
        elif isinstance(value, np.ndarray):
            source = value
        else:
            raise TypeError(f"{port.name}: expected a NumPy array or XH2 DeviceTensor")
        if tuple(source.shape) != tuple(port.shape) or np.dtype(source.dtype) != np.dtype(port.dtype):
            raise ValueError(f"{port.name}: expected {port.dtype} {port.shape}, got {source.dtype} {source.shape}")

    def set_inputs(self, *inputs):
        """Upload arrays or bind compatible device tensors in runtime port order."""
        with self._lock:
            self._ensure_open()
            if len(inputs) != len(self.input_info):
                raise ValueError(f"Expected {len(self.input_info)} inputs, got {len(inputs)}")
            for port, value in zip(self.input_info, inputs):
                self._validate_input(port, value)
            self._ready = self._complete = False
            self.input_ms = self.dispatch_ms = self.output_ms = None
            start = perf_counter_ns()
            for index, (port, value) in enumerate(zip(self.input_info, inputs)):
                if isinstance(value, self._device_tensor):
                    self._aliased.add(index)
                    self._model.set_dev_input(port.name, value)
                else:
                    if index in self._aliased:
                        self._model.set_dev_input(port.name, self._private_inputs[index])
                        self._aliased.remove(index)
                    self._model.set_input(port.name, value)
            self.input_ms = (perf_counter_ns() - start) / 1e6
            self._ready = True

    def dispatch(self) -> float:
        """Execute resident inputs once and return synchronized wall time in ms."""
        with self._lock:
            self._ensure_open()
            if not self._ready:
                raise RuntimeError("Bind all XH2 inputs before dispatch")
            self._complete = False
            self.dispatch_ms = self.output_ms = None
            start = perf_counter_ns()
            self._model.run()
            self._model.sync()
            self.dispatch_ms = (perf_counter_ns() - start) / 1e6
            self._complete = True
            return self.dispatch_ms

    def device_outputs(self) -> tuple:
        """Return live device buffers. The next dispatch overwrites their contents."""
        with self._lock:
            self._ensure_open()
            if not self._complete:
                raise RuntimeError("Dispatch the XH2 program before reading outputs")
            return self._outputs

    def outputs(self) -> tuple[np.ndarray, ...]:
        """Copy the latest synchronized outputs to independent host arrays."""
        with self._lock:
            buffers = self.device_outputs()
            start = perf_counter_ns()
            arrays = tuple(buffer.numpy() for buffer in buffers)
            self.output_ms = (perf_counter_ns() - start) / 1e6
            return arrays

    def run(self, *inputs) -> tuple[np.ndarray, ...]:
        with self._lock:
            self.set_inputs(*inputs)
            self.dispatch()
            return self.outputs()

    def benchmark(self, warmup: int = 2, runs: int = 30) -> dict:
        """Time resident dispatches. first_run_ms is the first sample in this call."""
        if warmup < 0 or runs < 1:
            raise ValueError("warmup must be nonnegative and runs must be positive")
        with self._lock:
            warm = [self.dispatch() for _ in range(warmup)]
            measured = [self.dispatch() for _ in range(runs)]
            return {
                "load_ms": self.load_ms,
                "input_ms": self.input_ms,
                "first_run_ms": warm[0] if warm else measured[0],
                "warmup_ms": warm,
                "measured_ms": measured,
                "mean_ms": statistics.fmean(measured),
                "median_ms": statistics.median(measured),
                "p95_ms": sorted(measured)[math.ceil(0.95 * runs) - 1],
            }
