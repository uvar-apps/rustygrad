# CUDA in rustygrad

The native Rust backend runs tensor graphs without Python. It targets the CUDA driver API used by [tinygrad's CUDA runtime](../tinygrad/runtime/ops_cuda.py). The separate `NV` userspace driver and multi-node execution are outside this comparison.

## Run on a local GPU

Build from the repository root with the CUDA toolkit on PATH. The default target is GPU 0 with NVRTC. Select a physical device with `Device::cuda(ordinal)` or parse a target. For example, `"CUDA:1:PTX".parse::<cuda::Target>()?.device()` selects the second visible device. A missing device produces an error when opened.

```sh
DEV=CUDA cargo run --release --features cuda --example xor
DEV=CUDA:PTX cargo run --release --features cuda --example xor
DEV=CUDA:NVCC cargo run --release --features cuda --example xor
```

```rust
use rustygrad::{Result, Tensor, TinyJit, cuda};

fn main() -> Result<()> {
    let target = cuda::Target::new(0);
    println!("{:?}", target.info()?);
    let x = Tensor::from([1., 2., 3.]).to(target.device()).materialize()?;
    let jit = TinyJit::capture([&x], |[a]| Ok([a.square().sum()]))?;
    let [y] = jit.run([&x])?;
    assert_eq!(y.item()?, 14.);
    Ok(())
}
```

## Implementation and limits

| Area | Native Rust behavior | Limits |
| --- | --- | --- |
| [Devices](src/cuda/runtime.rs) and [queues](src/cuda/queue.rs) | Primary context per visible GPU, nonblocking compute and copy streams, ordered timestamps, 32-bit timeline waits and writes, event joins and synchronization | The test laptop has one physical GPU. Cross-GPU synchronization and peer transfers still need a multi-GPU host. |
| [Storage](src/cuda/buffer.rs) | Device and pinned host allocation, host registration, imported device addresses, bounded views, readback, upload, device copies and peer copies | External memory requires an owner, correct size and alignment, and synchronization with other streams. Host registration assumes 4 KiB page alignment. |
| [Mutation](src/cuda/store.rs) | CUDA-backed assignments write through reshape, permutation, flip, shrink, bitcast, padding and disjoint windows. TinyJit records writes in capture order, including writes omitted from its outputs. | Repeated expansion and overlapping windows reject writes. Assignments are lazy. Realize the assigned tensor before reading an existing alias outside JIT. Already materialized independent results keep their previous values. |
| [Compiler](src/cuda/compiler.rs) and [cache](src/cuda/cache.rs) | NVRTC and NVCC compilation, PTX specialization, PTX assembly, cubin loading and disassembly, typed pointer and scalar arguments, 3D launch and dynamic shared memory | Kernel launches and cubin loading require the caller to uphold the documented unsafe contracts. The adapter retains linked modules for the process lifetime. |
| [PTX](src/cuda/ptx.rs) | Direct scalar lowering includes masks, movement, arithmetic, reductions, casts, compact floats, integer powers and Threefry | CUDA C via NVRTC handles expressions without a direct lowering, including sine and cosine, floating powers, some double-precision math, wide indexing and specialized tiled kernels. CUDA libdevice handles trigonometric argument reduction for large values. A PTX target can therefore require NVRTC. |
| [Symbolic compiler](SYMBOLIC.md) | Bind output sizes, scalar values, masks, offsets, strides and reduction counts without recompiling a `DynamicJit` graph. Plan storage per binding. | Single local device. CUDA C handles symbolic kernels and fused reduction consumers even when direct PTX is selected. Dynamic graphs have a restricted operation set. |
| [Kernel selection](src/cuda/search.rs) | Fusion, tiled matrix products, Tensor Cores, split reductions and optional CUDA-event timing of alternative schedules | Search covers general scalar launches and selected alternative reductions. It covers a subset of Python's beam search, rewrite and symbolic scheduling space. [Compatibility](COMPATIBILITY.md) lists broader tensor, JIT and model limits. |

Use `Tensor::cuda_buffer()` and `Tensor::from_cuda_buffer` to exchange Rust-managed storage. For a foreign allocation, retain the real owner in `CudaBuffer::from_external` and synchronize the producer before import. After a write, synchronize the target before using the pointer on an unrelated stream. The [native tests](tests/cuda_runtime.rs) demonstrate storage lifetimes, cross-stream ordering, rebinding and launching a custom kernel.

### Compiler controls

| Setting | Effect |
| --- | --- |
| `BEAM=N` with N positive | Time 32, 64, 128 and 256 thread blocks on first execution of a generated scalar program. For eligible reductions, also try the other serial or block reduction strategy. For flat FP32 CUDA C expressions, try two- and four-wide loads and stores when the element count permits. Retest up to N finalists when more than one remains. Each compiled program retains its winner for replay. Custom kernels, stores and copies are excluded from probing. |
| `NOOPT=1` | Disable CUDA specialization, block reductions, splitting and launch tuning. The general scalar compiler still fuses elementwise operations. |
| `TC=0` | Disable half-precision Tensor Core selection. |
| `SPLIT_REDUCEOP=0` | Disable split reductions. `REDUCEOP_SPLIT_THRESHOLD` sets the minimum contraction length, default 32768. `REDUCEOP_SPLIT_SIZE` caps the intermediate element count by a power of two, default exponent 22. |
| `CCACHE=0` or `CACHELEVEL=0` | Disable the persisted PTX cache. The default location is `$XDG_CACHE_HOME/rustygrad/cuda` or `$HOME/.cache/rustygrad/cuda`. Keep it private to the user running the compiler. The cache compares source, architecture, compiler, version and CUDA path. Sources with external includes bypass persistence. |
| `ASSERT_COMPILE=1` | Fail on a compiler cache miss for generated programs. Explicit uncached compilation is still available with `Renderer::compile`. |
| `DEBUG=2`, `4` or `5` | Print tuning decisions, generated source or PTX respectively. |

## Validate the native port

Activate the reference environment described in [the README](README.md#verify). Run the following commands at the repository root.

```sh
cargo test --features cuda --test cuda --test cuda_runtime --test symbolic --test parity -- --include-ignored --test-threads=12
cargo test --all-features --no-fail-fast -- --include-ignored --test-threads=12
DEV=CUDA python -m rust.bench --check-speed
```

The [cast matrix](tests/cuda_casts.py) builds independent results with unmodified tinygrad on CUDA. Native Rust runs the same 17 × 17 source and destination pairs on both NVRTC and PTX targets and compares the raw bytes for 16 inputs per pair. These inputs test finite nonnegative values. Additional Rust tests check signed values, infinities, NaNs, exponent boundaries, gradients, and all encoded FP16, BF16 and FP8 bit patterns. The [live comparisons](tests/parity.rs) check training and inference against Python, including a separate NVCC run.

For Compute Sanitizer, use the executable paths reported by `cargo test --features cuda --no-run`. The negative test `intentional_cuda_api_errors` deliberately requests a duplicate host registration and missing kernel names. Run it normally. Leave API error reporting enabled for the remaining tests.

```sh
compute-sanitizer --tool memcheck --target-processes application-only --error-exitcode 1 \
  "$test_binary" --include-ignored --test-threads=12 --skip intentional_cuda_api_errors
compute-sanitizer --tool racecheck --target-processes application-only --error-exitcode 1 \
  "$test_binary" --include-ignored --test-threads=12 --skip intentional_cuda_api_errors
```

The [symbolic update](VALIDATION.md#native-symbolic-execution-on-12-december-2026) reran both tools on `symbolic`, `cuda_runtime` and `core`. In the prior validation, memcheck reported zero errors across `cuda_runtime`, `cuda`, `core`, `dtype`, `indexing`, `linalg`, `interpreter`, `parity` and `multi`. Racecheck reported zero hazards across `cuda_runtime`, `cuda` and `core`. Both tools also ran the launch search directly with the following environment so the measured kernels run in the instrumented process.

```sh
for mode in memcheck racecheck; do
  RUSTYGRAD_TEST_SEARCH=search NOOPT=0 SPLIT_REDUCEOP=1 BEAM=2 DEBUG=2 \
    compute-sanitizer --tool "$mode" --target-processes application-only --error-exitcode 1 \
    "$cuda_runtime_binary" --exact compiler_controls_and_launch_search --test-threads=12
done
```

## Run upstream workloads on the Rust runtime

The optional [adapter](cuda_backend.py) supplies Rust contexts, stream handles, allocations, timestamps, compiler and function handles to Python tinygrad. The Python tensor API, scheduler, renderer and command encoder still run. This checks the runtime boundary. It cannot establish native graph or API parity. The adapter installs only in the calling process and leaves the checkout's Python implementation unchanged. A target property separates the two schedule caches. The adapter's PTX renderer asks tinygrad to decompose sine, log₂ and exp₂. This avoids large-angle errors from approximate sine and unsupported double-precision PTX instructions.

```sh
cargo build --release --features cuda --example cuda_backend
DEV=CUDA python -c 'from rust.cuda_backend import install; install(); from tinygrad import Tensor; print(Tensor([2., 3.]).square().tolist())'
```

For the upstream suites, use PyTorch 2.9.1 as pinned in [pyproject.toml](../pyproject.toml). The last command needs a CUDA-enabled PyTorch wheel. The commands below use Bash brace expansion. Repeat the first two test commands with `DEV=CUDA:PTX` to exercise the full PTX selection.

```sh
export OMP_NUM_THREADS=1
DEV=CUDA python -m pytest -n12 -q -p rust.cuda_backend \
  test/runtime/test_{ops,assign,jit,buffer,nn,optim,linalg,dtype,profiler,dtype_alu,gradient,custom_kernel,tensor_cores,transcendental}.py
DEV=CUDA python -m pytest -n12 -q -p rust.cuda_backend \
  test/runtime/test_{hcq2,symbolic_jit,symbolic_ops,symbolic_tensor,arange,flip,rearrange_einops,randomness,hashing,conv,indexing,setitem,attention,softmax_fusion,invalid_tensor,edgecases,range_movement,after,effect,tensor_data,jit_footguns,tensor}.py
DEV=CUDA:NVCC python -m pytest -n12 -q -p rust.cuda_backend test/runtime/test_{buffer,assign,gradient,custom_kernel}.py
DEV=CUDA python -m pytest -n12 -q -p rust.cuda_backend test/runtime/test_interop.py
```

### Upstream results on 12 December 2026

The host was a CachyOS laptop with one GeForce RTX 2070 Max-Q, 8,192 MiB VRAM, SM 7.5, CUDA 13.3.73 and driver 615.71.09. The reference checkout was `ed46a0d7e`. Skips and expected failures are reported separately. The first row combines both groups of tests in the first two commands. The PTX run repeats those groups. The NVCC run repeats a subset. The renderer counts overlap.

| Adapter run | Passed | Subtests passed | Skipped | Expected failures | Unexpected failures |
| --- | ---: | ---: | ---: | ---: | ---: |
| CUDA, both selections | 1,324 | 131 | 104 | 18 | 0 |
| CUDA interop with PyTorch 2.9.1+cu130 | 2 | 0 | 0 | 0 | 0 |
| CUDA PTX, both selections | 1,285 | 129 | 143 | 18 | 0 |
| CUDA NVCC subset | 226 | 13 | 16 | 8 | 0 |

The installed PyTorch 2.15 CPU build disagreed with three tests for the gradient of clipping and zero-height padding. The same failures reproduced with the original Python backend. The pinned PyTorch version cleared all three.

Seven tests for trigonometry and double-precision math failed with the unmodified Python PTX renderer. They passed through the adapter after the decomposition and cache changes. Native tests check large-angle sine, cosine, tangent and their gradients against Rust math functions, and double-precision logarithm and exponential round trips.
