"""tinygrad device for ahead-of-time compiled, single-output XH2 regions."""
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
from tinygrad import Tensor, dtypes
from tinygrad.device import Allocator, BufferStorage, Compiled, Program
from tinygrad.helpers import Target
from tinygrad.uop import Ops
from tinygrad.uop.ops import KernelInfo, ProgramInfo, UOp

from .runtime import XH2Program


@dataclass
class _Slot:
    # Each live output owns a separate model binding. Reusing an output address
    # across two live results would silently overwrite the earlier tensor.
    size: int
    upload: bytes | None = None
    program: XH2Program | None = None
    key: bytes | None = None
    views: dict = field(default_factory=dict)

    def close(self):
        for slot in self.views.values():
            slot.close()
        self.views.clear()
        if self.program is not None:
            self.program.close()
            self.program = None
        self.key = self.upload = None

    def input(self, port):
        if self.program is not None:
            return self.program.device_outputs()[0]
        if self.upload is None:
            raise RuntimeError("Uninitialized XH2 input")
        return np.frombuffer(self.upload, dtype=port.dtype).reshape(port.shape)


class XH2Allocator(Allocator):
    def _alloc(self, size, options):
        return BufferStorage(_Slot(size))

    def _free(self, storage, options):
        storage.buf.close()

    def _offset(self, buf, size, offset):
        # TinyJit packs scratch buffers into one virtual arena. Each complete
        # logical allocation needs its own SDK port binding, keyed by its span.
        if offset == 0 and size == buf.size:
            return buf
        if buf.upload is not None or buf.program is not None or offset < 0 or offset + size > buf.size:
            raise ValueError("Slicing a live XH2 port is unsupported")
        return buf.views.setdefault((offset, size), _Slot(size))

    def _copyin(self, dest, src):
        dest.close()
        dest.upload = bytes(src)

    def _copyout(self, dest, src):
        if src.program is not None:
            dest[:] = memoryview(src.program.outputs()[0]).cast("B")
            self.dev.downloads += 1
        elif src.upload is not None:
            dest[:] = src.upload
        else:
            raise RuntimeError("Uninitialized XH2 output")


class _Region(Program):
    def __init__(self, dev, obj, links):
        self.dev = dev
        self.key = obj.lib
        path, digest = json.loads(obj.lib)
        self.path = Path(path)
        if hashlib.sha256(self.path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"XH2 artifact digest mismatch for {path}")

    def __call__(self, output, *inputs, wait=False, **kwargs):
        if any(output is value for value in inputs):
            raise ValueError("An XH2 region needs a separate output buffer")
        if output.key != self.key:
            output.close()
            program = XH2Program(self.path)
            if len(program.output_info) != 1:
                program.close()
                raise ValueError("Expected one XH2 output")
            port = program.output_info[0]
            if np.prod(port.shape) * np.dtype(port.dtype).itemsize != output.size:
                program.close()
                raise ValueError("XH2 output size mismatch")
            output.program, output.key = program, self.key
            self.dev.loads += 1
        program = output.program
        start = time.perf_counter()
        values = [value.input(port) for value, port in zip(inputs, program.input_info, strict=True)]
        program.set_inputs(*values)
        program.dispatch()
        self.dev.dispatches += 1
        self.dev.uploads += sum(isinstance(x, np.ndarray) for x in values)
        return time.perf_counter() - start if wait else None


class XH2Device(Compiled):
    def __init__(self, device):
        if device != "XH2":
            raise ValueError("Only XH2 device 0 is supported")
        self.dispatches = self.uploads = self.downloads = self.loads = 0
        super().__init__(device, XH2Allocator(self), _Region)

    def synchronize(self, timeout=None):
        # The direct runtime completes each dispatch synchronously.
        pass

    def finalize(self):
        self.allocator.free_cache()


def register():
    """Expose the device to this process without installing into tinygrad."""
    sys.modules.setdefault("tinygrad.runtime.ops_xh2", sys.modules[__name__])


def run_region(path: Path, *inputs: Tensor) -> Tensor:
    """Create a schedulable tinygrad PROGRAM with a pinned XH2 artifact."""
    register()
    path = Path(path).resolve()
    meta = json.loads(path.with_suffix(".json").read_text())
    graph = meta["graph"]
    ports = [node for i, node in enumerate(graph["nodes"]) if node["op"] == "input" and str(i) not in meta["weights"]]
    result = graph["nodes"][graph["output"]]
    types = {"float16": dtypes.half, "float32": dtypes.float}
    for tensor, port in zip(inputs, ports, strict=True):
        if tensor.device != "XH2" or tensor.shape != tuple(port["shape"]) or tensor.dtype != types[port["dtype"]]:
            raise ValueError(f"XH2 input mismatch for {port}")
    return run_binary(path, inputs, result["shape"], types[result["dtype"]], meta["artifact_sha256"])


def run_binary(path, inputs, shape, dtype, digest):
    """Submit one static single-output schedule, including packaged device loops."""
    output = Tensor.empty(*shape, dtype=dtype, device="XH2")
    binary = json.dumps([str(path), digest]).encode()

    def kernel(*args):
        params = tuple(a.base for a in args)
        slots = tuple(range(len(params)))
        info = ProgramInfo(params=params, globals=slots, outs=(0,), ins=slots[1:], target=Target("XH2"))
        sink = UOp.sink(*params, arg=KernelInfo("xh2_" + path.stem))
        return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=params),
                                     UOp(Ops.SOURCE, arg=str(path)), UOp(Ops.BINARY, arg=binary)), arg=info)

    return output.custom_kernel(*inputs, fxn=kernel)[0]
