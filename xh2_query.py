"""Run Parakeet's first attention query projection on the XH2."""

from contextlib import contextmanager

import numpy as np
import tiiny_runtime
from tinygrad import Tensor


@contextmanager
def offload_query(model, artifact):
    if not tiiny_runtime.is_device_present():
        raise RuntimeError("The default XH2 device is unavailable")
    query = model.encoder.layers[0].self_attn
    original = query.linear_q
    graph = tiiny_runtime.load(str(artifact))
    counts = {"query_calls": 0, "xh2_dispatches": 0}
    try:
        input_name, output_name = graph.get_input_name(0), graph.get_output_name(0)
        batch, frames, width = graph.get_input_info(input_name).shape

        def linear_q(hidden):
            if hidden.ndim != 3 or hidden.shape[0] != batch or hidden.shape[-1] != width:
                raise ValueError(f"Unexpected attention input shape {hidden.shape}")
            values = hidden.numpy().astype(np.float16)
            result = np.empty(values.shape, dtype=np.float16)
            staging = np.zeros((batch, frames, width), dtype=np.float16)
            for start in range(0, values.shape[1], frames):
                inputs = values[:, start:start + frames]
                length = inputs.shape[1]
                staging.fill(0)
                staging[:, :length] = inputs
                graph.set_input(input_name, staging)
                graph.run()
                graph.sync()
                result[:, start:start + length] = graph.get_output(output_name).numpy()[:, :length]
                counts["xh2_dispatches"] += 1
            counts["query_calls"] += 1
            return Tensor(result, device=hidden.device).cast(hidden.dtype)

        query.linear_q = linear_q
        yield counts
    finally:
        query.linear_q = original
        graph.close()
