# CUDA performance against Python tinygrad

On 12 December 2026 the optimized Rust build had lower median warm replay time on all 11 workloads below. The measured speedups were 1.97× to 26.19× with ten replays per sample and 2.61× to 18.34× with one synchronized replay per sample. These comparisons cover CUDA dispatch and execution for the listed shapes on one laptop. They leave cold compilation, transfers, full training throughput, other devices and other shapes unmeasured.

## Reproduce

Use the repository root, a Python environment with NumPy and the CUDA and Rust toolchains described in the [build instructions](README.md). Keep other GPU workloads idle.

```sh
DEV=CUDA python -m rust.bench --check-speed
DEV=CUDA python -m rust.bench --check-speed --repeats 1
```

The [Python driver](bench.py) uses the local tinygrad checkout and builds the [Rust executable](examples/bench_compare.rs) in release mode. Both use TinyJit and identical inputs generated with NumPy seed 42. For FP16, the values are rounded to half before sharing. Each implementation makes ten untimed calls with inputs on the GPU and synchronizes. The clock covers repeated calls and a final CUDA synchronization per sample. Each cell below gives the median of 21 samples, divided by the number of calls in each sample. The timings include host dispatch, which can dominate short workloads. Timing excludes compilation, warmup, loading, input transfers and reading back the result.

The driver checks shapes, FP32 output dtype and every output value. It allows a relative error of 1e-5 plus the per-workload absolute tolerances in the driver to accommodate floating-point reduction order. The speed check is optional and fails if any selected Rust median exceeds Python's. Use positional case names to run a subset.

Hardware was a GeForce RTX 2070 Max-Q with 8,192 MiB, compute capability 7.5, NVIDIA driver 615.71.09 and CUDA 13.3.73 on CachyOS. The tests used Rust 1.98.1, Python 3.13.14, the Rust implementation at `ea1f7625e` and the unchanged Python tinygrad tree at `ed46a0d7e`. GPU clocks were dynamic. The driver ran Python first for each case. The two repeat settings came from separate runs, so clock changes and thermal conditions can affect the numbers.

## Direct comparison

Times are microseconds per replay. Speedup and maximum absolute error refer to the ten-replay run. The final two columns time one call followed by synchronization.

| Case | Python ×10 | Rust ×10 | Speedup | Max abs error | Python ×1 | Rust ×1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `half256` | 216.90 | 8.28 | 26.19× | 0 | 237.84 | 12.97 |
| `half1024` | 263.31 | 111.04 | 2.37× | 0 | 442.88 | 115.94 |
| `half_t` | 337.80 | 171.60 | 1.97× | 0 | 405.65 | 111.10 |
| `float` | 2779.64 | 908.12 | 3.06× | 0 | 2989.30 | 671.47 |
| `affine` | 205.09 | 38.40 | 5.34× | 0 | 245.55 | 43.35 |
| `rows` | 165.69 | 12.11 | 13.68× | 1.38e-05 | 190.56 | 16.94 |
| `sum` | 175.73 | 12.54 | 14.01× | 0.000214 | 195.08 | 17.08 |
| `softmax` | 207.40 | 27.01 | 7.68× | 4.66e-10 | 269.84 | 31.71 |
| `conv` | 233.80 | 43.28 | 5.40× | 0 | 285.43 | 49.80 |
| `classifier` | 399.53 | 147.63 | 2.71× | 1.49e-08 | 469.26 | 113.37 |
| `weight_grad` | 658.20 | 202.66 | 3.25× | 0 | 648.98 | 248.26 |

- `half256` and `half1024` multiply square FP16 matrices with FP32 accumulation. `half_t` multiplies a 512 × 1024 matrix by the transpose of 1536 × 1024 FP16 weights. `float` multiplies square 1024 × 1024 FP32 matrices.
- `affine`, `rows`, `sum` and `softmax` use 1024 × 1024 FP32 inputs. The operations are ReLU of 1.5x + y, last-axis sum, total sum and last-axis softmax.
- `conv` applies 32 filters of size 16 × 3 × 3 and ReLU to an 8 × 16 × 28 × 28 FP32 input.
- `classifier` runs 64 grayscale 28 × 28 images through two convolutions with 16 and 32 channels, each followed by ReLU and 2 × 2 max pooling, then an 800 × 10 projection and softmax. It uses synthetic inputs and weights.
- `weight_grad` computes the gradient with respect to W of the mean squared ReLU of XW. X and W are 512 × 512 FP32 matrices.

Short workloads are particularly sensitive to dispatch overhead and clock changes. For example, an earlier run at `4e7ee086f` measured 199.13 µs for Python and 13.06 µs for Rust on `half256`, a 15.25× ratio. The table reports the final run. The replay ratios include host overhead and should not be extrapolated to raw GPU throughput.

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
cp rust/examples/bench_compare.rs "$before/rust/examples/"
cargo build --manifest-path "$before/Cargo.toml" --target-dir "$before/target" \
  --locked --release --features cuda --example bench_compare
DEV=CUDA python -m rust.bench --baseline "$before/target/release/examples/bench_compare" --check-speed
```

## Compiler coverage

The [JIT pass](src/jit/opt.rs) shares pure subexpressions across outputs and simplifies adjacent views. The [scheduler](src/engine.rs) splits large reductions with few outputs. The [C renderer](src/cstyle.rs) narrows indices when every address fits and uses warp shuffles for CUDA FP32 sums and maxima.

[Matrix lowering](src/mma.rs) recognizes broadcast contractions and reordered 2D gradient axes. The [tiled half kernel](src/cuda/tiled_mma.cu) uses four warps, shared memory, vector loads and 16 × 8 × 8 Tensor Core instructions for compatible 64 × 64 tiles and K divisible by 32. Smaller aligned products retain the original warp schedule. The [FP32 kernel](src/cuda/tiled_float.cu) handles partial tiles using masked loads and stores.

[Window views](src/conv.rs) map stride and dilation directly onto input offsets. The [CUDA matcher](src/cuda/fusion.rs) selects a channel-tiled kernel for recognized FP32 grouped convolutions with at most 25 spatial taps. It also fuses stable FP32 last-axis softmax for rows of 128 to 4096 elements in rank-two or higher tensors. Other layouts can use the general renderer. These rules do not implement the full schedule search or all of the [upstream features](COMPATIBILITY.md).

## Validation

See [CUDA verification](CUDA.md) for the current runtime, numerical and upstream adapter tests. The measured cases use default settings including `BEAM=0`. Launch tuning is optional.

For the earlier implementation at `779aa4c30`, the all-features Rust run passed 104 tests, including live reference comparisons. Compute Sanitizer reported zero memory errors in the CUDA, core, interpreter and parity suites and zero race hazards in the CUDA suite. The [Rust MNIST example](examples/beautiful_mnist.rs) finished 70 Adam steps with batch size 512, seed 42 and final loss 0.07265. It classified 9,785 of 10,000 test images correctly. This checks training after changes to gradient lowering and floating-point reduction order. The Python reference checks passed 100 tests and 23 subtests. See [validation commands](VALIDATION.md).
