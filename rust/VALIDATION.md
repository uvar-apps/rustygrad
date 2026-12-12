# Rust port validation

The [CUDA guide](CUDA.md) describes the current device, memory and compiler tests. It reports runs of upstream Python tests through the Rust CUDA adapter separately from native Rust tests. The [paired benchmarks](PERFORMANCE.md) check warm replay against Python.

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
