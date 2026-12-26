"""Compile one XH2 greedy TDT step and its device control loop."""
from dataclasses import replace
import json
from pathlib import Path
import re
import shutil
import tempfile

import numpy as np
from .build_decoder import ROOT, _type, _linear, _activate, _add, _concat, prediction, load_nemo
from mlir_hmcc import ir
from mlir_hmcc.dialects import hmir
import tiiny_ir as tir
from tiiny_ir.xh2.compile.linking import _link_device
from .decoder import LOOP_SHAPE


def best(logits, start, end):
    section = hmir.SliceOp(_type(end - start), logits, [0, 0, start], [1, 1, end], [1, 1, 1]).result
    axis = ir.IntegerAttr.get(ir.IntegerType.get_signed(64), 2)
    return hmir.TopKOp(tir.TensorSpec((1, 1, 1), "int32").ir_type(), section, hmir.TopKAlgorithm.Stable,
                       axis=axis, k=1, largest=True, sorted=True, return_kind=hmir.TopKReturnKind.Index).result


def prepare_step(weights, cache, options):
    @tir.block
    def step(frame, embedding, state):
        projected, *states = prediction(weights, embedding, state)
        joint = _activate(_add(frame, projected), hmir.UnaryFunc.ReLU)
        logits = _linear(joint, weights["joint.joint_net.2.weight"], weights["joint.joint_net.2.bias"])
        ids = hmir.ConcatOp(tir.TensorSpec((1, 1, 2), "int32").ir_type(),
                            [best(logits, 0, 8193), best(logits, 8193, 8198)], 2).result
        return _concat(*states), ids

    builder = tir.GraphBuilder({"frames": tir.TensorSpec((1, 75, 640))})
    embed = builder.constant(tir.ConstantBinding("embedding", tir.TensorSpec((1, 8193, 640))))
    initial = builder.constant(tir.ConstantBinding("initial", tir.TensorSpec((1, 1, 2560))))
    frame = builder.view(builder.input("frames"), (1, 1, 640))
    token = builder.view(embed, (1, 1, 640), axis=1)
    outputs = builder.call(step, frame, token, initial, outputs=2)
    return tir.prepare(builder.build(outputs), options=options, cache_dir=cache)


def link_loop(compiled, options, work):
    """Reuse HMCC's block call ABI and scratch offsets, replacing the one-shot entry."""
    source = compiled.kernel.parent
    code = (source / "schedule.cpp").read_text()
    helpers, separator, entry = code.partition("HDPL_KEYWORD_DEVICE void sdk_entry(")
    bindings = re.findall(r"frame\.values\[(\d+)\] = ctx.constantMemSpaces\[(\d+)\];", entry)
    doc = json.loads(compiled.model.read_text())
    model = doc["Model"]
    kernel, = model["kernels"]
    frames, scratch = model["inputs"]
    state, ids = model["outputs"]
    if (not separator or [key for key, _ in bindings] != ["1", "2"]
            or "f.direct_outputs[0] ? outer[3]" not in helpers
            or "f.direct_outputs[1] ? outer[4]" not in helpers
            or frames["strides"] != [0, 1280, 2] or state["mem_size"] != 5120
            or ids["strides"] != [0, 0, 4] or ids["mem_size"] > 4096
            or [p["memspace"] for p in (frames, scratch, state, ids)] != [100000, 100001, 100003, 100004]):
        raise RuntimeError("Unexpected HMCC decoder step ABI")
    sizes = {h["memspace"] - 200000: h["size"] for c in kernel["constants"] for h in c["headers"]}
    if [sizes[int(slot)] for _, slot in bindings] != [8193 * 1280, 5120]:
        raise RuntimeError("Unexpected decoder embedding or initial state layout")
    # Keep both candidate states and the argmax output separate from all HMCC temporaries.
    base = (scratch["mem_size"] + 4095) & -4096
    size = base + 2 * 8192 + 4096
    scratch.update(mem_size=size, shape=[size // 2])
    trace = dict(ids, name=state["name"], memspace=state["memspace"],
                 shape=list(LOOP_SHAPE), mem_size=4 * LOOP_SHAPE[-1])
    kernel["inputs"] = model["inputs"]
    kernel["outputs"] = model["outputs"] = [trace]
    ports = json.loads((source / "ports.json").read_text())
    ports.update(outputs=[trace["name"]], graph_results=["decisions"], scratch_shape=scratch["shape"])
    (work / "ports.json").write_text(json.dumps(ports))
    (work / "model.json").write_text(json.dumps(doc))
    defines = (f"constexpr int embeddingSlot={bindings[0][1]}, initialSlot={bindings[1][1]};\n"
               f"constexpr int scratchOffset={base}, traceWords={LOOP_SHAPE[-1]};\n")
    (work / "schedule.cpp").write_text(helpers + defines + Path(__file__).with_name("tdt_loop.cpp").read_text())
    blocks = json.loads((source / "block_symbols.json").read_text())["blocks"]
    _link_device(work, options, tuple(Path(b["archive"]).parent for b in blocks),
                 entries=tuple(b["entry"] for b in blocks), external_table=True)
    return replace(compiled, kernel=work / "output.hu.kernel", model=work / "model.json")


def main():
    folder = ROOT / ".cache/full"
    _, tensors, _ = load_nemo(ROOT / ".cache/model/parakeet-tdt-0.6b-v3.nemo")
    weights = {k: v.numpy() for k, v in tensors.items() if k.startswith(("joint.", "decoder."))}
    options = tir.BuildOptions(ncore=2, jobs=3)
    compiled = prepare_step(weights, folder / "decoder-cache", options)
    inputs = {"embedding": weights["decoder.prediction.embed.weight"][None].astype(np.float16),
              "initial": np.zeros((1, 1, 2560), np.float16)}
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        graph = link_loop(compiled, options, Path(temp))
        artifact = graph.export(Path(temp) / "bundle", inputs.__getitem__)
        shutil.copyfile(artifact.hmm, folder / "decoder-loop.hmm")
        shutil.copyfile(artifact.hmm.parent / "ports.json", folder / "decoder-loop.ports.json")
    print("Compiled device decoder loop")


if __name__ == "__main__":
    main()
