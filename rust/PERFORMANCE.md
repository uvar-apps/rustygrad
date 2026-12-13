# CUDA performance against Python tinygrad

See [ROCm benchmarks on gfx1151](ROCM.md#benchmark-results) for the same twelve cases against the Python KFD+AMD and HIP backends.

On 12 December 2026 the optimized Rust build had lower median warm replay time on all 12 workloads below. The measured speedups were 2.01× to 37.25× with ten replays per sample and 2.97× to 22.96× with one synchronized replay per sample. These comparisons cover CUDA dispatch and execution for the listed shapes on one laptop. They leave cold compilation, transfers, full training throughput, other devices and other shapes unmeasured.

## Reproduce

Use the repository root, a Python environment with NumPy and the CUDA and Rust toolchains described in the [build instructions](README.md). Keep other GPU workloads idle.

```sh
DEV=CUDA python -m rust.bench --check-speed
DEV=CUDA python -m rust.bench --check-speed --repeats 1
```

The [Python driver](bench.py) uses the local tinygrad checkout and builds the [Rust executable](examples/bench_compare.rs) in release mode. Both use identical inputs generated with NumPy seed 42. Fixed-shape cases use TinyJit. The changing-width case compares Rust `DynamicJit` with Python `TinyJit`. For FP16, the values are rounded to half before sharing. Each implementation makes ten untimed calls with inputs on the GPU and synchronizes. The clock covers repeated calls and a final CUDA synchronization per sample. Each cell below gives the median of 21 samples, divided by the number of calls in each sample. The timings include host dispatch, which can dominate short workloads. Timing excludes compilation, warmup, loading, input transfers and reading back the result.

The driver checks shapes, FP32 output dtype and every output value, including all four widths of the symbolic case after timing. It allows a relative error of 1e-5 plus the per-workload absolute tolerances in the driver to accommodate floating-point reduction order. The speed check is optional and fails if any selected Rust median exceeds Python's. Use positional case names to run a subset.

<!-- --8<-- [start:cuda-results] -->

Hardware was a GeForce RTX 2070 Max-Q with 8,192 MiB, compute capability 7.5, NVIDIA driver 615.71.09 and CUDA 13.3.73 on CachyOS. The tests used Rust 1.98.1, Python 3.13.14, the Rust implementation at `c96d0fb4a` and the unchanged Python tinygrad tree at `ed46a0d7e`. GPU clocks were dynamic. The driver ran Python first for each case. The two repeat settings came from separate runs, so clock changes and thermal conditions can affect the numbers.

## Direct comparison

Times are median microseconds per replay over 21 samples. The ×10 columns time ten calls per synchronization. The ×1 columns time one call per synchronization. Maximum absolute error comes from the ten-replay run.

| Case | Python ×10 | Rust ×10 | Speedup ×10 | Max abs error | Python ×1 | Rust ×1 | Speedup ×1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `half256` | 167.71 | 15.41 | 10.88× | 0 | 189.56 | 11.97 | 15.83× |
| `half1024` | 438.71 | 165.33 | 2.65× | 0 | 397.33 | 113.01 | 3.52× |
| `half_t` | 295.40 | 147.16 | 2.01× | 0 | 394.92 | 120.84 | 3.27× |
| `float` | 2613.81 | 847.84 | 3.08× | 0 | 3175.38 | 640.21 | 4.96× |
| `affine` | 174.35 | 38.37 | 4.54× | 0 | 199.36 | 42.21 | 4.72× |
| `rows` | 145.04 | 11.88 | 12.21× | 1.38e-05 | 173.23 | 15.85 | 10.93× |
| `sum` | 148.89 | 12.27 | 12.13× | 0.000214 | 168.58 | 15.96 | 10.56× |
| `softmax` | 162.51 | 26.98 | 6.02× | 4.66e-10 | 239.18 | 30.97 | 7.72× |
| `conv` | 197.38 | 42.50 | 4.64× | 0 | 242.19 | 46.74 | 5.18× |
| `classifier` | 319.83 | 133.63 | 2.39× | 1.49e-08 | 427.02 | 106.50 | 4.01× |
| `weight_grad` | 614.46 | 200.15 | 3.07× | 0 | 607.81 | 204.91 | 2.97× |
| `symbolic` | 207.90 | 5.58 | 37.25× | 0.0115 | 227.24 | 9.90 | 22.96× |

- `half256` and `half1024` multiply square FP16 matrices with FP32 accumulation. `half_t` multiplies a 512 × 1024 matrix by the transpose of 1536 × 1024 FP16 weights. `float` multiplies square 1024 × 1024 FP32 matrices.
- `affine`, `rows`, `sum` and `softmax` use 1024 × 1024 FP32 inputs. The operations are ReLU of 1.5x + y, last-axis sum, total sum and last-axis softmax.
- `conv` applies 32 filters of size 16 × 3 × 3 and ReLU to an 8 × 16 × 28 × 28 FP32 input.
- `classifier` runs 64 grayscale 28 × 28 images through two convolutions with 16 and 32 channels, each followed by ReLU and 2 × 2 max pooling, then an 800 × 10 projection and softmax. It uses synthetic inputs and weights.
- `weight_grad` computes the gradient with respect to W of the mean squared ReLU of XW. X and W are 512 × 512 FP32 matrices.
- `symbolic` adds one to a prefix of each row in a 64 × 4096 FP32 buffer and sums each prefix. The width cycles through 17, 257, 1024 and 4096. Both benchmarks prepare the four bound values before timing. Rust resolves expressions, plans storage and launches on every call. The maximum absolute difference of 0.0115 occurred in a sum of roughly 4096 terms and passed the relative tolerance.

Short workloads are particularly sensitive to dispatch overhead and clock changes. For example, an earlier run at `4e7ee086f` measured 199.13 µs for Python and 13.06 µs for Rust on `half256`, a 15.25× ratio. The table reports the final run. The replay ratios include host overhead and should not be extrapolated to raw GPU throughput.

<!-- --8<-- [end:cuda-results] -->

## Before and after the earlier compiler changes

A separate run timed Python, then the original Rust implementation, then the optimized one using the same inputs and ten replays per sample. Both Rust builds passed the full numerical comparison with Python. The unchanged affine timing illustrates the difference between a compiler improvement and an existing advantage in dispatch time.

| Case | Python (µs) | Original Rust (µs) | Optimized Rust (µs) | Rust speedup |
| --- | ---: | ---: | ---: | ---: |
| `half256` | 202.44 | 51.76 | 15.47 | 3.35× |
| `half1024` | 489.33 | 1418.31 | 109.37 | 12.97× |
| `half_t` | 219.96 | 1258.87 | 96.00 | 13.11× |
| `float` | 2703.48 | 9687.46 | 884.18 | 10.96× |
| `affine` | 190.44 | 38.42 | 38.42 | 1.00× |
| `rows` | 152.62 | 17.68 | 13.13 | 1.35× |
| `sum` | 162.18 | 706.17 | 12.59 | 56.09× |
| `softmax` | 174.96 | 65.71 | 27.05 | 2.43× |
| `conv` | 224.66 | 1493.66 | 43.20 | 34.58× |
| `classifier` | 358.44 | 2661.93 | 104.98 | 25.36× |
| `weight_grad` | 481.87 | 1783.97 | 203.20 | 8.78× |

To reproduce this run, build the earlier code with the same benchmark example. Commit `f6a304891` added the initial harness to the original implementation at `0e1fc15f3`. The updated example adds the classifier and weight gradient. This uses an isolated build directory and leaves the working tree unchanged.

```sh
mkdir -p target
before=$(mktemp -d "$PWD/target/perf-baseline.XXXXXX")
git archive f6a304891 Cargo.toml Cargo.lock rust | tar -x -C "$before"
git show fb791abc8:rust/examples/bench_compare.rs > "$before/rust/examples/bench_compare.rs"
cargo build --manifest-path "$before/Cargo.toml" --target-dir "$before/target" \
  --locked --release --features cuda --example bench_compare
DEV=CUDA python -m rust.bench --baseline "$before/target/release/examples/bench_compare" --check-speed \
  half256 half1024 half_t float affine rows sum softmax conv classifier weight_grad
```

## Compiler coverage

The [symbolic compiler](SYMBOLIC.md) resolves expressions at launch and reuses compiled functions across shape changes. Fixed and symbolic CUDA schedules can fuse a single-use reduction with a pointwise consumer. The optional `BEAM` search includes two- and four-wide FP32 vector candidates for aligned flat expressions. Scalar and four-wide affine kernels had similar warm medians near 38.4 µs in alternating trials on this GPU, so the default uses scalar loads for that case.

The [JIT pass](src/jit/opt.rs) shares pure subexpressions across outputs and simplifies adjacent views. The [scheduler](src/engine.rs) splits large reductions with few outputs. The [C renderer](src/cstyle.rs) narrows indices when every address fits and uses warp shuffles for CUDA FP32 sums and maxima.

[Matrix lowering](src/mma.rs) recognizes broadcast contractions and reordered 2D gradient axes. The [tiled half kernel](src/cuda/tiled_mma.cu) uses four warps, shared memory, vector loads and 16 × 8 × 8 Tensor Core instructions for compatible 64 × 64 tiles and K divisible by 32. Smaller aligned products retain the original warp schedule. The [FP32 kernel](src/cuda/tiled_float.cu) handles partial tiles using masked loads and stores.

[Window views](src/conv.rs) map stride and dilation directly onto input offsets. The [GPU matcher](src/gpu/fusion.rs) selects a channel-tiled kernel for recognized FP32 grouped convolutions with at most 25 spatial taps. It also fuses stable FP32 last-axis softmax for rows of 128 to 4096 elements in rank-two or higher tensors. Other layouts can use the general renderer. These rules do not implement the full schedule search or all of the [upstream features](COMPATIBILITY.md).

## Validation

See [CUDA verification](CUDA.md) for the current runtime, numerical and upstream adapter tests. The measured cases use default settings including `BEAM=0`. Launch tuning is optional.

For the earlier implementation at `779aa4c30`, the all-features Rust run passed 104 tests, including live reference comparisons. Compute Sanitizer reported zero memory errors in the CUDA, core, interpreter and parity suites and zero race hazards in the CUDA suite. The [Rust MNIST example](examples/beautiful_mnist.rs) finished 70 Adam steps with batch size 512, seed 42 and final loss 0.07265. It classified 9,785 of 10,000 test images correctly. This checks training after changes to gradient lowering and floating-point reduction order. The Python reference checks passed 100 tests and 23 subtests. See [validation commands](VALIDATION.md).
