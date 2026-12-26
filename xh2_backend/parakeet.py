"""Install two verified XH2 graph regions in the existing tinygrad encoder."""
from contextlib import contextmanager
import hashlib
import json

import numpy as np
from tinygrad import Device, Tensor

from .device import register, run_region


def _check_weights(path, tensors):
    meta = json.loads(path.with_suffix(".json").read_text())
    for slot, tensor in enumerate(tensors, start=1):
        dtype = meta["graph"]["nodes"][slot]["dtype"]
        values = [t.numpy() for t in tensor] if isinstance(tensor, tuple) else [tensor.numpy()]
        data = np.ascontiguousarray(values[0] if len(values) == 1 else np.concatenate(values), dtype=dtype)
        if hashlib.sha256(data.tobytes()).hexdigest() != meta["weights"][str(slot)]:
            raise ValueError(f"{path}: checkpoint mismatch at input {slot}")


class _FirstLayer:
    def __init__(self, layer, residual, qkv):
        self.layer, self.residual, self.qkv = layer, residual, qkv
        norm, ffn = layer.norm_feed_forward1, layer.feed_forward1
        _check_weights(residual, [norm.weight, norm.bias, ffn.linear1.weight, ffn.linear2.weight])
        norm, attn = layer.norm_self_att, layer.self_attn
        _check_weights(qkv, [norm.weight, norm.bias, (attn.linear_q.weight, attn.linear_k.weight, attn.linear_v.weight)])

    def __call__(self, x, pos_emb, valid):
        # Match the two lazy subgraphs before tinygrad schedules the layer.
        layer = self.layer
        original = layer(x, pos_emb, valid)
        residual = x + 0.5 * layer.feed_forward1(layer._ln(layer.norm_feed_forward1, x))
        normalized = layer._ln(layer.norm_self_att, residual)
        attn = layer.self_attn
        projections = [op(normalized) for op in (attn.linear_q, attn.linear_k, attn.linear_v)]
        nodes = original.uop.toposort()
        if any(value.uop not in nodes for value in (residual, *projections)):
            raise RuntimeError("The encoder graph no longer matches the compiled regions")
        first = run_region(self.residual, x.half().to("XH2"))
        qkv = run_region(self.qkv, first)
        # Both the residual skip and the projected values feed the remaining
        # CPU attention graph. The edge between the two regions stays on XH2.
        parts = qkv.to(x.device).cast(x.dtype).chunk(3, dim=-1)
        replacements = {old.uop: new.uop for old, new in zip(projections, parts, strict=True)}
        replacements[residual.uop] = first.to(x.device).cast(x.dtype).uop
        return Tensor(original.uop.substitute(replacements))


@contextmanager
def offload_regions(model, folder):
    register()
    dev = Device["XH2"]
    report = json.loads((folder / "region-results.json").read_text())
    selected = report["fastest_resident"]
    paths = {}
    for name in ("residual", "qkv"):
        path = folder / selected[name]
        entry = next(row for row in report["candidates"] if row["artifact"] == path.name and row["name"] == name)
        meta = json.loads(path.with_suffix(".json").read_text())
        if entry["digest"] != meta["artifact_sha256"] or meta["name"] != name or not entry["relative_rmse"] < 0.01:
            raise ValueError(f"Unverified XH2 candidate {path}")
        paths[name] = path
    original = model.encoder.layers[0]
    model.encoder.layers[0] = _FirstLayer(original, **paths)
    before = {key: getattr(dev, key) for key in ("dispatches", "uploads", "downloads", "loads")}
    counts = {"xh2_regions": {key: path.name for key, path in paths.items()}}
    try:
        yield counts
    finally:
        model.encoder.layers[0] = original
        counts.update({"xh2_" + key: getattr(dev, key) - start for key, start in before.items()})
