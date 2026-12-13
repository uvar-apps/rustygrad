# Native CPU execution

The default CPU backend interprets Rust’s lowered tensor instructions. The optional [Clang backend](src/clang.rs) compiles kernels for the host, caches them in memory and reuses worker threads. The AVX-512 kernels and CPU benchmark described here are development changes after the 0.2.0 crate.

## Run on a CPU

Use a current stable Rust toolchain. Install Clang on PATH for the compiled backend. Run from the repository root. Both examples train the same network without Python.

```sh
DEV=CPU cargo run --locked --release --example xor
DEV=CPU RUSTYGRAD_CPU=clang cargo run --locked --release --features clang --example xor
DEV=CPU RUSTYGRAD_CPU=clang cargo run --locked --release --features clang --example bench_matmul -- 1024 21
```

Select both the `clang` feature and `RUSTYGRAD_CPU=clang` for compiled execution. Library callers use `Device::Cpu`. The example prints the timed kernel name. Use `DEBUG=4` to see generated C on a compiler miss.

## How kernels are selected

The [lowering pass](src/engine.rs) recognizes eligible operations before compiling the general scalar expression. The specialized kernels require x86-64 with AVX-512F and F16C. The runtime checks both features. Other hosts keep the general Clang path. Clang uses `-O2 -march=native -ffp-contract=off` and loads each compiled shared library into the current process. The specialized kernels explicitly use fused multiply-add.

| Profile name | Eligible inputs and execution |
| --- | --- |
| [`cpu_avx512_gemm`](src/clang/gemm.c) | Recognized FP16 or FP32 matrix products accumulating in FP32. The kernel packs a 128 × 32 panel of the right operand into 16 KiB, processes up to 64 rows per panel, and keeps an 8 × 32 output tile in registers. Masked columns and short row and contraction tails support nonmultiples of the tile sizes. It accepts transposed weights, shared weights across batches and independent batches. |
| [`cpu_avx512_conv2d`](src/clang/conv.c) | FP32 grouped NCHW convolution with unit horizontal stride and at most 25 filter positions. Each vector computes up to 16 adjacent pixels for one, four or eight output channels. A final mask handles the right edge. The [pattern check](src/conv/plan.rs) is shared with CUDA and ROCm. |
| General Clang kernels | The [C-style renderer](src/cstyle.rs) handles other layouts, dtypes and expressions, including partial batch broadcasts and horizontal convolution strides greater than one. |

The [matrix matcher](src/mma.rs) recognizes broadcast multiplies followed by reductions, including some reordered products from autograd. It skips small contractions and requires each matrix extent to fit in 32-bit indexing. The optimized FP16 path widens inputs before multiplication. The scalar path rounds the product to FP16 before widening. Fused FP32 arithmetic can also change low bits. Use `TC=0` to disable half matrix acceleration or `NOOPT=1` to bypass both specializations for diagnosis.

For at least 262,144 estimated operations and more than one output chunk, the compiled backend divides output storage among persistent Rayon workers. Threads own disjoint slices. The matrix path preserves rows and the convolution path keeps channel tiles together. Kernels with a single output element run serially. Set `RAYON_NUM_THREADS` before launching the process to control the default pool. Applications using Rayon may already configure this pool. The CPU interpreter and GPU-only builds do not need Rayon.

## Verify

Run the focused tests on a host with Clang. The last command needs the Python reference environment described in [the Rust guide](README.md#verify).

```sh
RUSTYGRAD_CPU=clang cargo test --locked --features clang --test clang -- --test-threads=12
RAYON_NUM_THREADS=3 RUSTYGRAD_CPU=clang cargo test --locked --features clang --test clang -- --test-threads=12
NOOPT=1 RUSTYGRAD_CPU=clang cargo test --locked --features clang --test clang -- --test-threads=12
DEV=CPU RUSTYGRAD_CPU=clang cargo test --locked --features clang,serve --no-fail-fast -- --include-ignored --test-threads=12
```

The [tests](tests/clang.rs) check selected kernel names as well as values. They cover the low bit of an FP16 product, odd dimensions, multiple batches per task, transposed and shared weights, JIT rebinding, both matrix gradients, grouped convolution with padding and dilation, and fallback behavior. The NPY interpreter supplies an independent computation for exactly representable test inputs.

## Benchmark against Python tinygrad

Use this checkout with Python and NumPy. The [driver](bench.py) builds [bench_cpu](examples/bench_cpu.rs) in release mode and sets `RUSTYGRAD_CPU=clang` for CPU runs. Keep other CPU workloads idle. The speed check fails if Rust has a higher median on any selected case. Run without it when characterizing a new host.

```sh
DEV=CPU python -m rust.bench --samples 21 --repeats 1 --check-speed
DEV=CPU python -m rust.bench --samples 21 --repeats 10 --check-speed
DEV=CPU RAYON_NUM_THREADS=1 python -m rust.bench --samples 11 --repeats 1 half256 half1024 float conv weight_grad
DEV=CPU BENCH_PROFILE=1 python -m rust.bench --samples 5 --repeats 2 conv classifier
```

For each case, the driver creates identical seeded inputs, warms each implementation ten times, checks the shape, FP32 dtype and every output against Python, and reports median microseconds per call. Timing includes dispatch and computation. Compilation, initial input preparation and output readback are excluded. The symbolic case changes slice widths between 17, 257, 1,024 and 4,096. Rust uses `SymbolicJit` with a cached schedule for each binding and verifies all four results. The other cases use `TinyJit`. See the [shared workloads](examples/gpu_bench/mod.rs) and [benchmark shapes](PERFORMANCE.md).

## Strix Halo results

<!-- --8<-- [start:cpu-results] -->

On 13 December 2026 the system was a Ryzen AI Max+ 395 running CachyOS with 16 cores online, SMT disabled, 128 GB unified memory, and two 32 MiB L3 caches. Rust 1.100.1 and Clang 23.1.1 targeted Zen 5. Python 3.13.14 with NumPy 2.5.5 used the checkout’s default `DEV=CPU` Clang renderer. Rust used the default 16-worker pool. The results compare the two implementations as configured. They include the effect of parallelism and apply to these workloads on this host.

All 12 cases passed the original output tolerances and ran faster than Python at both replay counts. The table shows median microseconds per replay over 21 samples for commit `5bffd9731`. The ×1 and ×10 columns use one and ten calls per sample respectively. Speedup is Python time divided by Rust time. The last column shows the maximum absolute output error across both runs.

| Case | Python ×1 | Rust ×1 | Speedup ×1 | Python ×10 | Rust ×10 | Speedup ×10 | Max error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `half256` | 1104.46 | 50.43 | 21.90× | 1046.24 | 63.37 | 16.51× | 0 |
| `half1024` | 106483.56 | 3151.60 | 33.79× | 110099.02 | 3237.92 | 34.00× | 0 |
| `half_t` | 83841.16 | 2400.50 | 34.93× | 83820.69 | 2575.01 | 32.55× | 0 |
| `float` | 297641.30 | 2281.72 | 130.45× | 295817.40 | 1906.29 | 155.18× | 0 |
| `affine` | 192.58 | 81.65 | 2.36× | 178.97 | 62.35 | 2.87× | 2.38e-07 |
| `rows` | 153.09 | 82.71 | 1.85× | 143.51 | 36.01 | 3.98× | 0 |
| `sum` | 467.30 | 409.83 | 1.14× | 463.84 | 416.91 | 1.11× | 0.000259 |
| `softmax` | 6311.91 | 858.09 | 7.36× | 6097.01 | 932.91 | 6.54× | 6.98e-10 |
| `conv` | 1389.60 | 64.47 | 21.55× | 1395.06 | 65.75 | 21.22× | 0 |
| `classifier` | 4046.99 | 1074.90 | 3.76× | 4061.33 | 809.29 | 5.02× | 1.49e-08 |
| `weight_grad` | 34961.85 | 550.08 | 63.56× | 32952.99 | 750.37 | 43.92× | 0 |
| `symbolic` | 394.64 | 31.89 | 12.38× | 448.61 | 21.96 | 20.43× | 0.000977 |

<!-- --8<-- [end:cpu-results] -->

## Controls and limitations

A separate 11-sample run limited Rayon to one worker. Rust was faster than Python by 3.77× for half256, 5.46× for half1024, 24.10× for float, 5.17× for conv and 9.99× for weight_grad. This control uses one replay per sample.

With the same harness applied to the previous Rust backend at `0e3aa7ae0`, the FP32 1,024 × 1,024 case took 349.26 ms compared with 2.52 ms for the optimized code in an 11-sample comparison. Convolution fell from 12.18 ms to 0.086 ms. The old half256 backend missed the existing tolerance on 58,649 of 65,536 elements due to intermediate rounding. Its timing is excluded. The optimized comparison uses the original tolerances.

The variable-width case was slower than the previous Rust backend in single-call samples. A 101-sample rerun measured 29.31 µs compared with 25.45 µs previously. Each sample in that run timed just one of four different widths. When every sample covered all four widths, three 101-sample runs measured 19.01–22.36 µs per call compared with 51.34–56.23 µs previously. Use `--baseline /path/to/old/bench_cpu --samples 101 --repeats 4 symbolic` with a saved executable for this comparison.

The separate `bench_matmul` example checks the first output element, then profiles individual kernels. For 128 × 128 half inputs, the specialized kernel took 23.40 µs and the generic kernel with `NOOPT=1` took 3,638.23 µs over 21 samples. The 1,024 × 1,024 specialized kernel took 2.71 ms, or about 792 GFLOPS. Use the paired driver above for full-output validation. These timings do not measure model throughput or first-call latency.
