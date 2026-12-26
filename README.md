Warning: truncated output (original token count: 5267)
Total output lines: 215

# Parakeet on the Tiiny Pocket

This project runs NVIDIA Parakeet TDT 0.6B v3 on the Tiiny Pocket. Tinygrad schedules five XH2 programs from spectral input through the final greedy decision. The Pocket CPU prepares spectra and turns token IDs into text.

For 5.42 seconds of speech, the [paired comparison](results/pocket-cached-predictor-v3.json) measured **59.62 ms** warm median PCM to text and 63.40 ms p95 with predictor caching. The separate [loopback HTTP benchmark](results/pocket-cached-http-v3.json) measured 62.78 ms median, including request processing. Both used CPU cores 0 and 11. See the [implementation plan](XH2-PLAN.md) for scope.

## Set up a fresh checkout

Initialize the pinned [parakeet-tinygrad](https://github.com/johnrobinsn/parakeet-tinygrad) submodule and its environment on a Linux x86-64 build host. Run these commands from the repository root with Git and uv installed.

```bash
git submodule update --init --recursive
uv sync --project upstream --python 3.12 --frozen
uv venv --python 3.12 .cache/xh2-compiler
uv pip install --python .cache/xh2-compiler/bin/python tiiny-export-env==0.2.0
```

Obtain [NVIDIA's v3 checkpoint](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3) separately. Save it as `.cache/model/parakeet-tdt-0.6b-v3.nemo` and verify it with `sha256sum -c results/checkpoint.sha256`. Model weights, compiled programs, SDK binaries and credentials are excluded from Git.

On the Pocket, prepare a writable directory containing the same checkpoint at its root, the pinned submodule source in `upstream/` and an ARM64 Python 3.12 environment at `venv/` with the upstream dependencies and `tiiny-runtime-base==0.2.0`. Use a working XH2 driver and authenticated SSH access. The launcher defaults to `tiiny@tiinyhost.local` on port 3588. Set `XH2_HOST` and `XH2_PORT` to override those defaults. Supply an existing SSH control socket via `XH2_SOCKET` if needed.

```bash
export XH2_WORKDIR=/absolute/path/to/prepared/directory/on/pocket
bash run_pocket_full.sh --build
```

## Benchmark fixture

The fixture is John Robinson’s published `upstream/samples/hello.wav`, a 5.4187-second mono 16 kHz PCM recording. The target transcript is “The quick brown fox jumps over the lazy dog. Parakeet is now running on tinygrad.” The upstream port is pinned at `783041c77a90b8f4abb1820af6a58d43bbe97c6f` and tinygrad at `7a829f31f872f883c2233e34ecf25762dffbc44e`. The tinygrad comparison uses NVIDIA’s Parakeet-TDT-0.6B-v3 checkpoint. Its SHA-256 is `3cbdc85877e668ca7b82d0d56770eb1fac76691f55d6b97545e8d61ca588d10d`.

## Parakeet v3 from PCM to text

Run from the prepared checkout with the Pocket's temporary Python environment and an authenticated SSH connection. The default reuses the weights already deployed on the Pocket. Use this for quick iterations.

```bash
bash run_pocket_full.sh
```

[The launcher](run_pocket_full.sh) sends only Python source by default. It writes the most recent verified run to `results/pocket-full-latest.json`. If the Pocket's temporary files have expired, restore the prepared environment, then use `--reuse-build` to transfer the local model package. Use `--build` for a fresh build and deployment. The model package includes 1,360,050,496 bytes of XH2-formatted encoder weights. The device decoder adds 55,922,304 bytes including its own embedding table. The stripped encoder graph was 565,320 bytes including a 396,665-byte kernel. The source NeMo checkpoint uses a different tensor layout. The host SDK folds normalization, precomputes relative-position projections and packs the weights for the selected schedule.

Set `XH2_RUNS` to change the number of measured replays. The default is five. The prepared host and Pocket environments are described below. The package uses the fixed v3 checkpoint and a 541-frame mel input (86,560 through 86,719 samples at 16 kHz). The encoder masks seven padded frames out of 75. Other lengths require rebuilding the affected graphs. The FP16 spectral input has a range check that rejects loud inputs on overflow.

[The runner](run_full.py) prepares windowed spectra on the Pocket CPU. TinyJit schedules five XH2 programs in order.

1. [Mel filter bank](xh2_backend/features.py), log, normalization and padding.
2. [Strided convolution](build_subsample.py) and the input projection.
3. [One 24-step device loop](build_encoder.py) with per-layer weights. Each iteration executes both tinygrad feed-forward blocks, [relative-position attention](xh2_backend/attention.py), [masked convolution](xh2_backend/conformer_conv.py), residuals and normalization.
4. The encoder side of the [joint network](xh2_backend/build_decoder.py).
5. [Greedy TDT decoding](xh2_backend/tdt_loop.cpp) with two LSTM layers, joint projection, token and duration argmax and a bounded frame loop.

The five calls use one upload and one download. The upload contains 541 frames of 256 FP16 bins, or 276,992 bytes. The XH2 gather expands each frame into 128 filters of twelve bins each. The earlier CPU expansion uploaded 1,661,952 bytes. The final 2,816-byte result holds a decision count, final frame and up to 680 packed token and duration pairs. A blank preserves the previous predictor inputs. The tenth decision on one frame forces an extra frame advance. [The build](xh2_backend/build_loop.py) uses the private cpp-v2 linker and generated schedule ABI in Tiiny SDK 0.2.0. Pin that version. The feed-forward blocks use tinygrad graph lowering. Other operations use model-specific Tiiny IR and the greedy loop uses HDPL C++.

Timing starts with PCM in memory and ends with the decoded string. The first call includes TinyJit capture and weight loading. Reversed audio checks that replay consumes fresh input. The launcher checks repeated tokens, transfer counts, model reuse and agreement with the saved Pocket CPU transcript. One clip cannot establish general recognition accuracy.

### Reusing predictor state on XH2

A blank leaves both the previous token and the committed LSTM state unchanged. The [device schedule](xh2_backend/tdt_loop.cpp) keeps the candidate state and its 640-channel projection in separate scratch buffers. The next frame reuses both until the decoder emits a token. The joint classifier runs for every decision. The [two argmax reductions](xh2_backend/build_loop.py) produce 16-bit indices inside XH2 and keep the original 32-bit trace format. Weight and activation precision are unchanged.

[Thirty paired warm runs per input](results/pocket-cached-predictor-v3.json) alternated the order of the previous and current decoder on the same Pocket. Times include spectrum preparation through text formatting. All returned decision buffers matched. The previous loop ran the predictor once per decision.

| Input | Decisions | Predictor calls now | Previous median | Current median | Current p95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Speech | 33 | 30 | 61.87 ms | 59.62 ms | 63.40 ms |
| Reversed | 51 | 12 | 72.73 ms | 59.97 ms | 64.13 ms |
| Silence | 17 | 1 | 52.37 ms | 47.15 ms | 52.43 ms |
| One-second circular shift | 35 | 31 | 62.72 ms | 61.65 ms | 65.77 ms |

To repeat the comparison, save the previous decoder from commit `738bee2` as `full/previous-loop.hmm` with its sidecar `full/previous-loop.ports.json`. Build the current decoder with `python -m xh2_backend.build_loop` in the host compiler environment and deploy with `bash run_pocket_full.sh --loop-only`. Copy [compare_loops.py](compare_loops.py) to the prepared Pocket project and run there.

```bash
PYTHONPATH=upstream:. OPENBLAS_NUM_THREADS=1 DEV=XH2 CACHEDB="$PWD/tinygrad.db" \
  taskset -c 0,11 venv/bin/python compare_loops.py full/previous-loop.hmm
```

The [extended check](check_loop.py) also matched the fused host loop on all 1,446 token and duration decisions across 41 test inputs. The timing and agreement results are limited to variants of one recording plus silence.

### Tinygrad replay

[The runner](run_full.py) keeps a fixed input tensor for each serialized inference stream. It copies the spectrum into the existing XH2 allocation, runs the same TinyJit graph and copies the result into a fresh array. This relies on the pinned tinygrad allocator API. The graph still performs one upload and one download.

The [paired replay test](results/pocket-replay-paired-v3.json) alternated the order for 48 pairs, after two warm-ups per path. Reusing the input and copying through the allocator reduced median PCM-to-text time from 66.05 to 60.75 ms (8.0%). P95 fell from 72.86 to 69.45 ms. The full decoder buffers matched. The first call of the [earlier 30-run test](results/pocket-replay-v3.json) took 480.55 ms after 70.59 ms of setup.

Run the following on the prepared host with the current model installed on the Pocket. CPU affinity applies to these processes only.

```bash
XH2_CPU_LIST=0,11 bash run_pocket_full.sh --verify-replay
XH2_CPU_LIST=0,11 XH2_RUNS=30 bash run_pocket_full.sh
XH2_CPU_LIST=0,11 bash run_pocket_full.sh --compare-xh2
```

[Extended verification](check_loop.py) compared all 1,446 token and duration decisions against the fused decoder on 41 inputs, including changes in gain, time shifts, reversal, repetition and silence. All matched. These inputs are derived from a single recording and silence. The benchmark measures equivalence to the reference implementation and does not establish word error rate on new speech.

### Earlier device decoder benchmark

In the compiler environment, run `python -m xh2_backend.features` and `python -m xh2_backend.build_loop` to build the compact input and device decoder. Use `bash run_pocket_full.sh --loop-only` to add both to a Pocket with the fused model installed. [The check](check_loop.py) compares token and duration pairs against the fused path for speech, reversal, silence, a one-second circular shift and a repeat. The two paths agreed on all 169 decisions. An experimental HMFP8 decoder changed the shifted clip's tokens and was excluded.

Run `bash run_pocket_full.sh --compare-xh2` to compare all three paths over loopback HTTP without Studio. The [earlier 30-round comparison](results/pocket-loop-v3.json) before input reuse used all six orders equally and the same FFT preparation for each path. The PCM timer excludes HTTP and WAV parsing. Each row used the same 5.4187-second audio and text.

| XH2 decoder | Decoder dispatches | Median PCM to text | Median HTTP | p95 HTTP |
| --- | ---: | ---: | ---: | ---: |
| Split predictor and joint | 63 | 110.61 ms | 114.48 ms | 139.03 ms |
| Fused step | 33 | 94.29 ms | 97.04 ms | 114.99 ms |
| Device loop | 1 | 70.19 ms | 72.74 ms | 77.49 ms |

The runner prefers `loop` when available, then `fused`, then `split`. Pass `--decoder` to `run_full.py` on the Pocket to select one explicitly. For process-local CPU affinity, set `XH2_CPU_LIST=0,11` on the launcher. These were the highest-capacity CPUs on the tested Pocket. A [separate PCM run](results/pocket-loop-affinity-v3.json) with `XH2_CPU_LIST=0,11 XH2_RUNS=30 bash run_pocket_full.sh` measured **64.49 ms** warm median, 72.46 ms p95 and 577.52 ms for the first call after setup. Affinity applies only to the launched process. The table above used the default scheduler.

### On-device Studio comparison

With the model deployed, load `nvidia/Parakeet-TDT-0.6B-V3` in Studio and run `bash run_pocket_full.sh --compare` from the prepared checkout. This uses the existing Tiiny CLI credential through SSH stdin. The [comparison client](compare_local.py) runs on the Pocket and uses only loopback IPs. Its temporary HTTP server exits with the test. The latest result goes to `results/pocket-local-latest.json`. Set `XH2_RUNS` to a positive multiple of six to change the default 30 rounds. Restore Studio's previous load state after testing.

The current launcher compares Studio, fused and device loop when the loop is installed. The [earlier comparison](results/pocket-local-v3.json) used one 5.4187-second WAV, the same multipart body, a new loopback connection per call, two warm-ups per path and all six request orders five times each. The timer covered connection creation…267 tokens truncated… setup. The median warm latency was 134.47 ms and nearest-rank p95 was 152.44 ms. The [first five-run trial](results/pocket-full-v3-initial.json) had a warm median of 135.74 ms.

| Stage | Warm median | Transfers per utterance |
| --- | ---: | --- |
| Windowed spectrum and selection on ARM | 6.87 ms | None |
| Four tinygrad XH2 calls through the joint encoder projection | 47.08 ms | One upload and one download |
| Greedy decode and formatting | 78.75 ms | 30 predictor and 33 joint round trips |

Stage medians are independent. The [FP32 comparison](results/pocket-full-accuracy.json) measured relative RMS errors of 0.398% at the mel output, 1.420% after subsampling and 0.403% at the final encoder output. End-to-end timing excludes SSH, WAV reading, checkpoint metadata and test checks. The Store reference below includes a Wi-Fi request and has a different timing boundary.

## Earlier layer-0 experiments

From this checkout, with the prepared Pocket SSH session and benchmark directory available, run the following command.

```bash
bash run_pocket_regions.sh --reuse-build
```

Omit `--reuse-build` to rebuild from the checkpoint. The launcher uses the current project’s compiler environment at `.cache/xh2-compiler` and Python 3.12 tinygrad environment at `upstream/.venv`. The host needs `tiiny-export-env==0.2.0` and the upstream dependencies. The Pocket needs the same pinned upstream source in `upstream/`, `venv/bin/python` with its dependencies plus `tiiny-runtime-base==0.2.0`, clang, and `parakeet-tdt-0.6b-v3.nemo` at the working directory root. The current Pocket environment is temporary. For a different prepared session use `XH2_HOST`, `XH2_PORT`, and `XH2_WORKDIR` and an authenticated SSH connection.

[build_regions.py](build_regions.py) captures tinygrad UOps before kernel scheduling. The [lowering pass](xh2_backend/lowering.py) recognizes static tensor expressions and the [compiler](xh2_backend/compiler.py) generates Tiiny IR and calls HMCC. The [device](xh2_backend/device.py) registers XH2 for the current Python process and emits precompiled tinygrad PROGRAM calls. The [runtime](xh2_backend/runtime.py) owns the model bindings and checks layout compatibility before linking device buffers. For a prepared region, initialize the adapter and pass a matching tensor.

```python
from pathlib import Path
import numpy as np
from tinygrad import Tensor
from xh2_backend.device import register, run_region

register()
x = Tensor(np.ones((1, 75, 1024), dtype=np.float16), device="XH2")
y = run_region(Path("regions/double-75x1.hmm"), x)
np.testing.assert_array_equal(y.numpy(), np.full(x.shape, 2, dtype=np.float16))
```

The [benchmark](benchmark_regions.py) evaluates one and two cores for seven graphs. It checks outputs against FP32 speech activations or NumPy reference operations, exercises changing inputs through TinyJit, then chooses the lowest resident median for each graph. Timings use five warm-ups and 30 measured synchronous executions. Separate transfer measurements include Python and SDK overhead. These timings describe the tested workload and provide a starting point for a wider kernel search.

The [Parakeet adapter](xh2_backend/parakeet.py) replaces two matching subgraphs from layer 0 with the selected programs and verifies their frozen weight digests. The first runs normalization, both feed-forward matrices, SiLU, scaling and the residual connection. The second reads that output on the NPU and runs normalization plus concatenated Q, K and V projections. Both programs use FP16 inputs and block floating-point matrix operands. LayerNorm uses FP32 statistics and FP16 affine parameters. Other inference work stays on the Pocket CPU. The initial implementation supports this fixed 75-frame bucket and one output tensor per region. General automatic scheduling of arbitrary XH2 tensor expressions remains open.

The launcher writes [kernel measurements](results/xh2-regions.json) and [full transcription results](results/pocket-qkv-v3.json) after checking the CPU transcript and transfer counts. Run the host regression suite with the same compiler environment.

```bash
PYTHONPATH="$PWD/upstream/.venv/lib/python3.12/site-packages" DEV=CPU:LLVM \
  .cache/xh2-compiler/bin/python -m unittest xh2_backend.test_lowering xh2_backend.test_runtime xh2_backend.test_compiler xh2_backend.test_full
```

## Run on the Pocket CPU and GPU

Stage this directory and the upstream source on the Pocket. Use an AArch64 Python 3.12 environment with the pinned tinygrad, `numpy`, `pyyaml`, and `huggingface-hub`. Point `PATH` at clang 16 and put the checkpoint beside the runner. The bring-up used Debian’s clang 16 packages extracted into a temporary directory on the Pocket.

```bash
python run_tinygrad.py --device CPU:CLANG --checkpoint parakeet-tdt-0.6b-v3.nemo
```

The Mali-G720 driver ships at `/opt/cixgpu-pro/lib/aarch64-linux-gnu/`. Create an ICD file containing the absolute path to its `libmali.so`. Pass `OCL_ICD_VENDORS` with the ICD file path and `LD_LIBRARY_PATH` with the driver directory and any staged clang libraries. `HCQ_RUNTIME_DEV=CPU:CLANG` selects clang for tinygrad’s host queue code.

```bash
HCQ_RUNTIME_DEV=CPU:CLANG PARALLEL=2 PARAKEET_CHUNK=1 python run_tinygrad.py --device CL --checkpoint parakeet-tdt-0.6b-v3.nemo
```

Both commands report model load separately, then time two warm-ups and three synchronized transcription runs. The Pocket Store runtime reference uses `nvidia/Parakeet-TDT-0.6B-V3`, build `20261111`. Load it in TiinyOS and run `python run_tiiny_reference.py` from a client on the same network. This uses the Tiiny CLI’s saved API credential and reports Wi-Fi HTTP round-trip latency. One fixture can reveal a transcription difference. Overall accuracy and throughput require a larger benchmark.

## XH2 bring-up

Run `build_xh2_smoke.py` on a Linux host with `tiiny-export-env==0.2.0` and the pinned tinygrad on `PYTHONPATH`. It lowers two tinygrad FP16 tensor operations and builds `double-twice.hmm`. To test the resulting artifact on the Pocket, run `python run_xh2_smoke.py double-twice.hmm` in the same AArch64 Python environment with `tiiny-runtime-base==0.2.0`.

`build_xh2_projection.py` builds a 64-frame, 1024-channel projection. With `--weights` it takes a NumPy `.npy` matrix in `[input, output]` order. The Parakeet experiment used the actual checkpoint tensor `encoder.layers.0.self_attn.linear_q.weight`, transposed and converted to FP16. Extract it from the pinned checkpoint using the upstream loader.

```bash
PYTHONPATH=upstream upstream/.venv/bin/python - <<'PYTHON'
import numpy as np
from parakeet_tinygrad.weights import load_nemo

_, weights, _ = load_nemo(".cache/model/parakeet-tdt-0.6b-v3.nemo")
query = weights["encoder.layers.0.self_attn.linear_q.weight"].numpy()
np.save("linear-q-fp16.npy", np.ascontiguousarray(query.T, dtype=np.float16))
PYTHON
python build_xh2_projection.py --weights linear-q-fp16.npy
```

With the projection artifact and its matching weights on the Pocket, run:

```bash
OPENBLAS_NUM_THREADS=1 python run_xh2_smoke.py --projection-weights linear-q-fp16.npy encoder-projection.hmm
python run_tinygrad.py --device CPU:CLANG --checkpoint parakeet-tdt-0.6b-v3.nemo --xh2-query encoder-projection.hmm --warmup 0 --runs 1
```

The hybrid command sends the first encoder layer’s query projection to the XH2 and keeps the remaining model on the chosen tinygrad device. It disables tinygrad JIT capture so the host runtime call executes on every inference. Use the artifact from the exact weights in the checkpoint passed to the command. The direct XH2 test reports execution with input already resident. The hybrid result includes data copies and the rest of the model.

## Measured on the Pocket

| Path | Result on the 5.42-second clip |
| --- | ---: |
| XH2 and ARM, full model | 0.134 s median of 30 warm runs |
| ARM CPU, tinygrad and clang | 12.93 s median of three warm runs |
| Mali-G720 GPU, tinygrad and the CIX OpenCL driver | 8.63 s median of three warm runs |
| ARM CPU with linked XH2 feed-forward residual and QKV | 12.94 s median of three warm runs |
| CPU with the first query projection on XH2 | 21.20 s for one cold run after model load, with two XH2 dispatches |
| TiinyOS Store Parakeet | 0.637 s median of three warm Wi-Fi HTTP requests |

The Mali run used one decoder step per compiled graph and took 172.14 s on its first warm-up after model load. The CPU used the upstream default of eight steps. The Mali process hit its time limit immediately after writing all three measurements and transcripts.

These full transcriptions agreed, including “Tinegrid” for “tinygrad.” The isolated XH2 projection took 0.315 ms per execution with inputs resident, averaged over ten runs. The XH2 output’s relative root-mean-square error was 0.0125% against the FP16 CPU reference. The full hybrid timings include the transfers and host work.

### Linked XH2 results

The [initial run](results/pocket-qkv-v3-initial.json) took 13.20 s per clip at the warm median. The [repeat](results/pocket-qkv-v3.json) took 12.94 s. Neither showed a speedup over the 12.93 s CPU baseline. Each clip used one activation upload, two XH2 launches and two downloads for the CPU attention path. The combined QKV output had 0.0503% relative RMS error against the FP32 reference after both launches.

Both trials selected the two-core programs. These timings exclude input and output copies and measure 30 executions per program after five warm-ups.

| Program | [Initial median / p95](results/xh2-regions-initial.json) | [Repeat median / p95](results/xh2-regions.json) |
| --- | ---: | ---: |
| Normalized feed-forward block with residual | 0.586 / 2.090 ms | 0.638 / 66.376 ms |
| Normalized QKV projections | 0.262 / 0.302 ms | 0.333 / 67.785 ms |

The repeat shuffled the program order. The cause of the intermittent delays remains unknown. Compare repeated runs under controlled device load before choosing a schedule for latency-sensitive use.
