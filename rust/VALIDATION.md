# Rust port validation

## Zen 5 CPU on 13 December 2026

The [CPU guide](CPU.md) describes the compiled backend at `5bffd9731` on a Ryzen AI Max+ 395. The [paired measurements](CPU.md#strix-halo-results) compare Rust with the checkout’s Python CPU renderer. Both the interpreter and Clang backend trained the XOR example to loss 0.001007 at step 100.

| Check | Outcome |
| --- | --- |
| Native `clang,serve` suite with live Python comparisons | 94 passed, including doctests. Zero failures or ignored tests. |
| [Focused Clang tests](tests/clang.rs) | All five passed with 1, 3 and 16 Rayon workers, in separate `NOOPT=1` and `TC=0` runs, and from an unpacked Cargo archive. All five also passed on the Intel i7-9750H without AVX-512. |
| Generated C | All five tests passed with Clang AddressSanitizer and UndefinedBehaviorSanitizer instrumentation of the generated shared libraries. Leak detection was disabled. Disassembly of the matrix kernel showed packed FP32 fused multiply-add instructions using ZMM registers. |
| Regressions | Default Rust suite on the Intel host passed 72 tests with 12 ignored. The eight shared matrix and convolution tests passed separately on the RTX 2070 Max-Q and gfx1151. |

## GPU validation

The [CUDA guide](CUDA.md) describes the current device, memory and compiler tests. It reports runs of upstream Python tests through the Rust CUDA adapter separately from native Rust tests. The [paired benchmarks](PERFORMANCE.md) check warm replay against Python.

## ROCm on 13 December 2026

The [ROCm guide](ROCM.md) includes reproduction commands, compiler controls, and [48 paired measurements](ROCM.md#benchmark-results). Validation used a single Radeon 8060S (`gfx1151`) on an AMD Ryzen AI Max+ 395 with 128 GB shared memory. The Rust backend ran through HIP on the installed ROCm stack. The Python comparisons used the tinygrad checkout in this repository. Multi-node execution is excluded.

| Check | Outcome |
| --- | --- |
| Native `rocm,serve` Rust suite at `4ceb16683` | 126 passed including live comparisons and doctests, zero failures, zero ignored. This includes the [shared matrix tests](tests/cuda.rs) and [ROCm runtime tests](tests/rocm_runtime.rs). |
| Symbolic execution | All 11 cases passed in the standard build and with `NOOPT=1 NO_MEMORY_PLANNER=1`. After warming, the 10 Rust-only cases passed in a fresh process with `ASSERT_COMPILE=1`. The Python reference used `KFD+AMD`. |
| Runtime and compiler | All 289 scalar source and destination pairs on 16 finite inputs matched the Python GPU reference byte for byte. Native tests covered HIPRTC, hipcc, assembly, 3D launches, dynamic shared memory, cache reuse, streams, signals, mapped memory, aliases, replay, launch search and matrix gradients. |
| Adapter group one | 925 passed, 76 passing subtests, 78 skipped and eight expected failures across 14 upstream runtime files. |
| Adapter group two | 409 passed, 62 passing subtests, 16 skipped and ten expected failures across 22 upstream runtime files. |
| Regression checks | The CUDA feature suite on the RTX 2070 Max-Q passed 125 tests including live comparisons. CUDA adapter tests for buffers, assignment, gradients and custom kernels passed 226 tests with 13 passing subtests, 16 skips and eight expected failures. The default CPU tests, all-feature Clippy, formatting, Ruff and mypy passed. |

The two adapter groups used `DEV=HIP`, PyTorch 2.9.1+cpu for reference comparisons and 12 pytest workers. They test Python tinygrad over Rust runtime services. Their pass counts exclude skipped and expected-failure cases. The native Rust API remains subject to the [compatibility limits](COMPATIBILITY.md).

### GGUF generation and local serving

The following checks used greedy decoding and the same GGUF bytes for Python and Rust. Checkpoint files stay outside Git. The generated IDs matched in order.

| Checkpoint | Prompt | Generated token IDs |
| --- | --- | --- |
| stories15M Q8_0 | `Once upon a time` | `29892 727 471 263 2217 7826 4257 365 2354 29889 2296 18012` |
| Qwen3-0.6B Q8_0 | `The capital of France is` | `12095 13 576 6722 315 9625 374 1083 279 6722` |

The legacy stories15M file omits `llama.attention.head_count_kv` and `tokenizer.ggml.pre`. For the Python generation check, the reference harness defaulted the KV head count to the attention head count and looked up the four prompt pieces in the checkpoint vocabulary, prefixed with BOS. The input IDs were `1 9038 2501 263 931`. This comparison verifies model generation with that prompt. Python's current tokenizer loader cannot open the original metadata directly. The Rust loader read it unchanged. Qwen used both loaders as supplied.

The local Rust chat service ran Qwen on ROCm. The streamed and ordinary responses produced the same generated text through the 10-token limit. The repeated request reused 13 of 14 prompt tokens. These were correctness checks. No token throughput claim follows from the tensor benchmarks.

## Native symbolic execution on 12 December 2026

The [symbolic compiler comparison](SYMBOLIC.md) covers the Rust implementation through `cd1debf81` on the RTX 2070 Max-Q. The all-features Rust run passed 136 tests across the crate, with zero failures and zero ignored. The [symbolic suite](tests/symbolic.rs) passed all 11 tests both with the default settings and with `NOOPT=1 NO_MEMORY_PLANNER=1`. In a fresh process the ten tests independent of Python passed with `ASSERT_COMPILE=1` after warming the cache. The [Python reference](tests/symbolic_reference.py) supplied 442 FP32 values from the checkout's native CUDA compiler for attention, mean, variance, argmax and convolution. Rust matched them within 1e-5 times the larger of 1 and the absolute reference value.

Compute Sanitizer memcheck and racecheck each passed the symbolic, core and CUDA runtime suites, plus the CUDA schedule search run directly. The intentional CUDA API error test ran outside the sanitizer. One initial concurrent racecheck reported an internal launch tracking failure. Serial and isolated 12-thread reruns and the final 12-thread pass completed with zero errors and hazards. The [performance report](PERFORMANCE.md) covers 12 workloads, including changing slice widths.

For the unmodified Python implementation, the three symbolic runtime files passed 40 tests on CUDA. The two NULL symbolic test files passed 280 cases and 60 subtests with one expected failure in `test_variable_divmod`. The NULL tests require the Z3 version pinned in `pyproject.toml`. These counts describe Python's own behavior. They are separate from the Rust assertions and the adapter results.

```sh
cargo test --features cuda --test symbolic -- --include-ignored --test-threads=12
ASSERT_COMPILE=1 cargo test --features cuda --test symbolic -- --include-ignored --test-threads=12 --skip live_python_symbolic_reference
OMP_NUM_THREADS=1 DEV=CUDA python -m pytest -n12 -q test/runtime/test_symbolic_{jit,ops,tensor}.py
OMP_NUM_THREADS=1 python -m pytest -n12 -q test/null/test_symbolic_tensor.py test/null/test_uop_symbolic.py
```

## Earlier CUDA checks on 12 December 2026

The Rust code at `ea1f7625e` passed all 124 tests in the all-features run with live reference checks enabled. This is a count across the crate, including CPU, GPU, integration and documentation tests. Compute Sanitizer reported zero memory errors in nine suites and zero race hazards in three. The [CUDA guide](CUDA.md#validate-the-native-port) lists the coverage and the separate test for intentional API errors.

With the optional adapter, the selected upstream CUDA tests passed 1,324 cases and 131 subtests, plus two PyTorch GPU interoperability tests. There were 104 skips and 18 expected failures. The [PTX and NVCC results](CUDA.md#upstream-results-on-12-december-2026) repeat some of these cases. This host has a single physical GPU, so peer transfers and multi-GPU execution remain unverified.

## Earlier baseline

These observations are for the Rust implementation at `d2f50d5a1` against the Python checkout at `ed46a0d7e`, tested on 12 December 2026. They cover selected workloads. See [compatibility](COMPATIBILITY.md) for the missing features and [build instructions](README.md) for dependencies and dataset setup.

### Test host

CachyOS x86-64 laptop with an NVIDIA GeForce RTX 2070 Max-Q, 8,192 MiB of VRAM, compute capability 7.5, driver 615.71.09 and CUDA 13.3.73. The toolchains were Rust 1.98.1, Clang 22.1.8 and Python 3.13.14. The CUDA, OpenCL and Vulkan tests used the same NVIDIA GPU. The port required no manual changes to kernel modules.

### Workloads

| Workload | Result |
| --- | --- |
| [Rust tests](tests) | 96 passed with all features and live reference tests enabled. No failures or ignored tests. |
| [MNIST training](examples/beautiful_mnist.rs) | CUDA with seed 42, 70 optimizer steps, batch size 512 and final training loss 0.07112. Correct on 9,782 of 10,000 test images. |
| [Dense transformers](tests/model.rs) | The first 12 greedy tokens from stories15M Q8_0 on CUDA and WebGPU matched Python for the prompt `Once upon a time`. The first 10 generated tokens from Qwen3-0.6B Q8_0 on CUDA matched the reference text for `The capital of France is`. |
| [Chat service](tests/serve.rs) | A local OpenAI client received matching streamed and non-streamed replies from Qwen3-0.6B Q8_0 on CUDA. The repeat request reused 25 prompt tokens. |
| [ONNX](tests/onnx_reference.py) | Eleven graphs compared with ONNX Runtime. A separate graph checked the seeded dropout mask and scaled outputs against Python tinygrad. |
| [CUDA memory checks](tests/cuda.rs) | Compute Sanitizer memcheck reported zero errors in the 13 suites listed below. Racecheck reported zero hazards for the parallel reduction and Tensor Core tests. |
| [Reference tree](../test) | 100 selected Python tests and 23 subtests passed. These run the Python implementation. |

The all-features run includes checks that generate reference values with Python. The compiled Rust examples do not require Python.

### Reproduce

Run from the repository root in an environment with the [test dependencies](README.md#verify). The upstream chat tests also use the `openai`, `requests` and `jinja2` packages with a local server.

```sh
cargo fmt --all --check
cargo clippy --all-targets --all-features -- -D warnings
cargo test --all-features --no-fail-fast -- --include-ignored --test-threads=12
python -m mypy tinygrad/
python -m ruff check .
OMP_NUM_THREADS=1 DEV=CPU python -m pytest -n12 -q \
  test/null/test_dtype.py test/null/test_nn.py test/null/test_assign.py \
  test/null/test_jit.py test/null/test_llm_server.py test/runtime/test_linalg.py \
  test/runtime/test_optim.py test/runtime/test_nn.py test/runtime/test_llm_moe.py
```

For memory checking, build with `cargo test --features cuda --no-run`. Use the executable printed by Cargo for each suite. The suites were `core`, `cuda`, `dtype`, `indexing`, `interpreter`, `linalg`, `multi`, `gguf`, `hf`, `parity`, `model`, `onnx` and `profile`. Set `test_binary` to one of the printed paths.

```sh
compute-sanitizer --tool memcheck --target-processes application-only \
  --error-exitcode 1 "$test_binary" --include-ignored --test-threads=12
```

### Kernel timing

The [matrix benchmark](examples/bench_matmul.rs) measured a compiled 1,024 × 1,024 product with half inputs and float32 accumulation. One warmup preceded 21 timed launches per configuration. The median CUDA event duration was 2.67 ms for the SM 7.5 matrix instruction path and 83.92 ms with `TC=0`. These figures exclude compilation and host transfers. They describe this kernel and shape on one laptop. The two paths round products differently.

```sh
DEV=CUDA cargo run --release --features cuda --example bench_matmul -- 1024 21 target/rg-tc-1
TC=0 DEV=CUDA cargo run --release --features cuda --example bench_matmul -- 1024 21 target/rg-tc-0
```
