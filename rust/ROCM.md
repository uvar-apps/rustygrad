# ROCm on AMD GPUs

Enable `rocm` to run the Rust tensor API, graph compiler, autograd, TinyJit and symbolic execution on the HIP runtime. The crate loads HIP and HIPRTC when first needed. Matrix products outside the native tile rules use rocBLAS or the general reduction compiler. The ROCm feature builds independently of CUDA.

## Run

Use a 64-bit Linux system with access to the AMD GPU and a current stable Rust toolchain. The tested installation has `libamdhip64.so`, `libhiprtc.so` and `librocblas.so` under `/opt/rocm/lib`. Set `ROCM_PATH` for a different installation. The compiler tools and device libraries must support your GPU. No driver or kernel module changes are needed on a working ROCm setup.

```sh
export ROCM_PATH=/opt/rocm
export PATH="$ROCM_PATH/bin:$PATH"
export LD_LIBRARY_PATH="$ROCM_PATH/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export RUSTUP_TOOLCHAIN=stable
DEV=ROCM cargo run --release --features rocm --example xor
DEV=ROCM cargo run --release --features rocm --example llm -- target/llm/stories15M-q8_0.gguf "Once upon a time" 12
DEV=ROCM cargo run --release --features rocm,serve --example serve -- target/llm/Qwen3-0.6B-Q8_0.gguf 8000 4096
```

The last two examples use local GGUF files. The server listens on loopback. Use `Device::Rocm` for GPU 0, `Device::rocm(1)` for GPU 1 or `Device::from_env()?` to honor `DEV`. Both `ROCM` and `HIP` select the Rust HIP backend. A missing device produces an error.

```rust
use rustygrad::{Result, Tensor, TinyJit, rocm};

fn main() -> Result<()> {
    let t = rocm::Target::new(0);
    println!("{:?}", t.info()?);
    let x = Tensor::from([1., 2., 3.]).to(t.device()).materialize()?;
    let jit = TinyJit::capture([&x], |[x]| Ok([x.square().sum()]))?;
    assert_eq!(jit.run([&x])?[0].item()?, 14.);
    Ok(())
}
```

## Compiler and runtime

| Area | Implementation |
| --- | --- |
| Compilation | `DEV=ROCM:0:HIPRTC` is the default. `HIPCC` calls hipcc to emit an ELF code object. `AMDGCN` emits textual assembly with hipcc, assembles it with LLVM MC and links it with LLD. The latter two paths require the ROCm toolchain. See [compiler](src/rocm/compiler.rs). |
| Kernel API | `Target::compile_hip`, `emit_assembly`, `assemble`, `load_code`, `rocm::disassemble` and typed `Arg` values support native kernels, 3D launches and dynamic shared memory. Load trusted objects only. The caller of an unsafe launch must match the function ABI, bounds, synchronization and access rules. Implement `CustomKernel::hip` for an explicit HIP source operation. |
| Device queues | [Compute and copy streams](src/rocm/queue.rs) support joins, HIP event timing, timestamps and mapped 32-bit signals. Queued waits need a producer. The HIP timeline uses an unsigned greater-than-or-equal comparison. |
| Memory | [RocmBuffer](src/rocm/buffer.rs) supports stream-ordered allocation, bounded views, host mapping, registration, external pointers, upload, readback and device copies. `Tensor::from_rocm_buffer` validates size and alignment. Retain the allocation owner and synchronize external work before import. Synchronize before another stream uses a returned pointer. Host registration requires page alignment. |
| Mutation | [View assignment](src/gpu/store.rs) and TinyJit replay include writes through reshape, transpose, flip, shrink, bitcast, padding and disjoint windows. Realize a lazy assignment before observing it through an alias. Repeated expansion and overlapping windows reject writes. |
| Graph lowering | [Fusion](src/gpu/fusion.rs), split reductions, projection of views into indices, reduction consumers, [launch search](src/gpu/search.rs) and [symbolic binding](src/gpu.rs) share code with CUDA. See [symbolic limits](SYMBOLIC.md). |
| Matrix products | For gfx11, [WMMA](src/rocm/wmma.hip) accumulates FP16 products in FP32 using 64×128 tiles or 128×64 tiles for transposed weights, with K divisible by 32. [FP32](src/rocm/sgemm.hip) uses 64×64 tiles with K divisible by 16 for regular weights. [rocBLAS](src/rocm/gemm.rs) handles other recognized products, including shared and strided batches. Instruction rounding and accumulation order can change low bits. |

`BEAM=N` times alternative block sizes, vector widths and reduction schedules on the first replay of eligible kernels. `NOOPT=1` disables specialization, `TC=0` disables half matrix acceleration and `SPLIT_REDUCEOP=0` disables split reductions. Use `ROCM_WMMA=0` or `ROCM_SGEMM=0` to compare with rocBLAS. `ROCM_POOL_MB` caps reusable device buffers per thread at 128 MiB by default. Zero disables this additional cache. Equal-sized allocations stay on their original device stream.

The [disk cache](src/gpu/cache.rs) checks source, architecture, compiler mode, version, installation path and payload checksum. Keep the user cache private. The default directory is `$XDG_CACHE_HOME/rustygrad/rocm` or `$HOME/.cache/rustygrad/rocm`. `CCACHE=0` or `CACHELEVEL=0` bypasses disk caching. `ASSERT_COMPILE=1` rejects a compiler miss. `DEBUG=2` reports tuning decisions, `DEBUG=4` prints generated kernels and `DEBUG=5` adds assembly. `BENCH_PROFILE=1` prints a separate profiled replay before timing.

## Benchmark results

For profiling and launch tuning, a successful HIP query can occasionally return an invalid time interval. Since 0.3.0, Rust falls back to the host time from event submission through synchronization for that sample. This includes host overhead. Set `DEBUG=2` to see when it happens. HIP API errors still propagate.

<!-- --8<-- [start:rocm-results] -->

On 13 December 2026 the AMD Ryzen AI Max+ 395 with Radeon 8060S graphics (`gfx1151`, 40 compute units, 128 GB unified memory) ran Rust faster on all 12 warm-replay cases against both Python backends. The host ran CachyOS, ROCm gfx1151 package 10.1.0-1, Rust 1.100.1, Python 3.13.14 and NumPy 2.5.5. Both implementations came from the same checkout. Python used its original runtime. The Rust executable ran directly on HIP.

Times below are median microseconds per replay over 31 samples. The ×25 columns divide the elapsed time for 25 replays and one synchronization by 25. The ×1 columns synchronize every replay. The clock includes host dispatch and GPU work. It excludes compilation, transfers, ten warmups and readback. The harness checks shapes, FP32 dtype and all outputs from deterministic seed 42, including every symbolic width. Its relative tolerance is 1e-5 with a per-case absolute tolerance. The maximum absolute difference is shown for each case.

### Python KFD+AMD versus native Rust

| Case | Python ×25 | Rust ×25 | Speedup ×25 | Python ×1 | Rust ×1 | Speedup ×1 | Max abs error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `half256` | 68.28 | 8.48 | 8.05× | 93.54 | 14.43 | 6.48× | 0 |
| `half1024` | 97.45 | 88.77 | 1.10× | 156.05 | 98.19 | 1.59× | 0 |
| `half_t` | 195.25 | 83.34 | 2.34× | 236.80 | 83.99 | 2.82× | 0 |
| `float` | 812.91 | 242.42 | 3.35× | 897.33 | 255.66 | 3.51× | 0 |
| `affine` | 70.58 | 16.21 | 4.35× | 97.86 | 21.41 | 4.57× | 0 |
| `rows` | 56.35 | 10.89 | 5.18× | 88.14 | 15.60 | 5.65× | 1.38e-05 |
| `sum` | 49.22 | 13.55 | 3.63× | 70.82 | 18.03 | 3.93× | 0.000214 |
| `softmax` | 52.43 | 14.73 | 3.56× | 88.33 | 20.03 | 4.41× | 4.66e-10 |
| `conv` | 73.41 | 18.04 | 4.07× | 137.35 | 24.22 | 5.67× | 0 |
| `classifier` | 107.41 | 53.02 | 2.03× | 194.37 | 77.96 | 2.49× | 1.49e-08 |
| `weight_grad` | 100.95 | 89.45 | 1.13× | 152.72 | 105.32 | 1.45× | 0 |
| `symbolic` | 134.57 | 4.77 | 28.21× | 156.11 | 11.32 | 13.79× | 0.0115 |

### Python HIP versus native Rust

| Case | Python ×25 | Rust ×25 | Speedup ×25 | Python ×1 | Rust ×1 | Speedup ×1 | Max abs error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `half256` | 76.93 | 8.38 | 9.17× | 140.98 | 14.47 | 9.74× | 0 |
| `half1024` | 106.47 | 89.70 | 1.19× | 184.11 | 99.47 | 1.85× | 0 |
| `half_t` | 194.77 | 81.75 | 2.38× | 296.53 | 94.90 | 3.12× | 0 |
| `float` | 798.22 | 235.95 | 3.38× | 906.55 | 249.06 | 3.64× | 0 |
| `affine` | 76.84 | 16.00 | 4.80× | 145.41 | 23.30 | 6.24× | 0 |
| `rows` | 61.12 | 10.90 | 5.61× | 94.43 | 15.94 | 5.92× | 1.38e-05 |
| `sum` | 63.34 | 13.56 | 4.67× | 100.02 | 18.94 | 5.28× | 0.000214 |
| `softmax` | 66.89 | 14.79 | 4.52× | 123.84 | 20.34 | 6.09× | 4.66e-10 |
| `conv` | 84.37 | 18.25 | 4.62× | 143.09 | 23.79 | 6.01× | 0 |
| `classifier` | 141.09 | 53.01 | 2.66× | 221.02 | 72.58 | 3.05× | 1.49e-08 |
| `weight_grad` | 103.63 | 86.58 | 1.20× | 199.69 | 104.97 | 1.90× | 0 |
| `symbolic` | 142.55 | 4.76 | 29.97× | 166.62 | 10.26 | 16.24× | 0.0115 |

Short dispatches and clock changes can affect the ratios. The narrowest advantage was the large square half product against KFD+AMD at 25 replays per sample. These measurements cover these shapes and warm schedules. Cold compilation, sustained training and end-to-end LLM serving need separate measurements.

<!-- --8<-- [end:rocm-results] -->

Use the [benchmark driver](bench.py) and [shared Rust cases](examples/gpu_bench/mod.rs) with NumPy installed. Keep other GPU workloads idle. `KFD+AMD` explicitly selects the kernel driver interface for Python tinygrad. `HIP` uses Python tinygrad's HIP runtime. Run each setting from the repository root.

```sh
for dev in KFD+AMD HIP
do
  for repeats in 25 1
  do
    DEV="$dev" python -m rust.bench --samples 31 --repeats "$repeats" --check-speed
  done
done
```

## Verification

The [native tests](tests/rocm_runtime.rs) run on real hardware. The live references also require Python with NumPy, ONNX and ONNX Runtime. The [CUDA suite](tests/cuda.rs) uses ROCm when built with `rocm` alone. The tests include every source and destination pair of the 17 scalar types on a fixed set of 16 inputs. Other cases exercise compact storage, rounding boundaries and special values.

```sh
DEV=CPU cargo test --locked --features rocm,serve --no-fail-fast -- --include-ignored --test-threads=1
NOOPT=1 NO_MEMORY_PLANNER=1 cargo test --features rocm --test symbolic -- --include-ignored --test-threads=1
ASSERT_COMPILE=1 cargo test --features rocm --test symbolic -- --include-ignored --test-threads=1 --skip live_python_symbolic_reference
cargo clippy --features rocm,serve --all-targets -- -D warnings
```

The first command sets the default device for Python subprocesses. Rust tests explicitly select the GPU and the GPU reference tests request `KFD+AMD`. Run the cache check after warming the default configuration. The [validation record](VALIDATION.md) separates Rust results from upstream adapter tests.

## Upstream Python adapter

The optional [adapter](rocm_backend.py) lets Python tinygrad use Rust HIP device discovery, streams, buffers, timestamps, compilation and kernel handles. Python keeps its frontend, renderer, scheduler and command encoder. Its renderer supplies its own vector declarations, so the adapter calls hipcc with HIP headers disabled. Use the checkout's test dependencies, including PyTorch 2.9.1 for the CPU comparisons.

```sh
cargo build --release --features rocm --example rocm_backend
export OMP_NUM_THREADS=1
DEV=HIP python -m pytest -n12 -q -p rust.rocm_backend \
  test/runtime/test_{ops,assign,jit,buffer,nn,optim,linalg,dtype,profiler,dtype_alu,gradient,custom_kernel,tensor_cores,transcendental}.py
DEV=HIP python -m pytest -n12 -q -p rust.rocm_backend \
  test/runtime/test_{hcq2,symbolic_jit,symbolic_ops,symbolic_tensor,arange,flip,rearrange_einops,randomness,hashing,conv,indexing,setitem,attention,softmax_fusion,invalid_tensor,edgecases,range_movement,after,effect,tensor_data,jit_footguns,tensor}.py
```

## Scope

The tested machine has one physical AMD device. Cross-GPU copies, other GPU generations and multi-node workloads were outside the measurements. Native execution uses the installed HIP runtime. Python's direct AMD driver and full rewrite system remain distinct. AMDGCN assembly comes from the LLVM toolchain. Rust does not have an independent direct AMD ISA renderer. [Compatibility](COMPATIBILITY.md) tracks wider API, model and symbolic gaps.
