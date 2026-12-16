# rustygrad

The native Rust crate in this checkout supports lazy tensor computation, gradients, training and inference. It runs independently of Python. **The repository port is incomplete.** See [compatibility and gaps](COMPATIBILITY.md) for the limits of each subsystem, [validation](VALIDATION.md) for the measured results and [the generated inventory](COVERAGE.md) for public name comparisons.

Install [rustygrad-rs](https://crates.io/crates/rustygrad-rs) with `cargo add rustygrad-rs@0.3.0`. Import it as `rustygrad` in Rust code. See the [crate README](CRATE.md) for the dependency declaration and a gradient example. To use a local checkout, set `rustygrad = { package = "rustygrad-rs", path = "/path/to/rustygrad/rust" }` under `[dependencies]`.

Run commands from the repository root. The default CPU backend interprets tensor operations in Rust. Optional Cargo features enable native compilation and hardware backends.

| Feature | What it enables | Host requirements |
| --- | --- | --- |
| `cuda` | [Indexed CUDA devices, NVRTC, NVCC and PTX](CUDA.md) | CUDA toolkit with `nvcc` on PATH, NVRTC, NVIDIA driver |
| `rocm` | [AMD HIP runtime, HIPRTC, hipcc and AMDGCN assembly](ROCM.md) | Linux with HIP, HIPRTC and rocBLAS. hipcc and ROCm LLVM for offline compilation and assembly |
| `opencl` | OpenCL C compilation and execution on the first GPU | OpenCL loader and GPU driver with fp64 support for compact float conversion |
| `webgpu` | WGSL compute shaders on the high-performance Vulkan adapter | A hardware Vulkan driver. The complete WebGPU tests require native wgpu extensions for 64-bit integers and doubles. |
| `clang` | [Compiled CPU kernels, persistent workers and AVX-512](CPU.md) when `RUSTYGRAD_CPU=clang` | Clang on PATH and a host that supports shared libraries |
| `serve` | Local chat service, template rendering, tool call parsing and streaming | A trusted local checkpoint |
| `hevc` | Annex B video decoding to NV12 with FFmpeg | FFmpeg development libraries, pkg-config and libclang. CUDA decoding also needs CUVID support in FFmpeg and the NVIDIA driver |

## Capture a GPU graph with variable dimensions

Use [DynamicJit](SYMBOLIC.md) to compile a fixed expression once and change input sizes, offsets and scalar parameters at replay. The guide includes a differentiable example and a comparison with Python tinygrad’s compiler. Use `SymbolicJit` when the capture closure needs concrete sizes or GPU writes.

## Start with XOR

Use a current stable Rust toolchain with the 2024 edition. These commands train the same two-layer network on each backend.

```sh
cargo run --release --example xor
DEV=CUDA cargo run --release --features cuda --example xor
DEV=ROCM cargo run --release --features rocm --example xor
DEV=CL cargo run --release --features opencl --example xor
DEV=WEBGPU cargo run --release --features webgpu --example xor
DEV=CPU RUSTYGRAD_CPU=clang cargo run --release --features clang --example xor
```

`DEV=PYTHON` runs the Rust instruction interpreter with 32 lanes. `DEV=PYTHON::sm_75` also emulates the register layout of aligned Turing tensor products. Both run on the host and work without a Python installation. Select `DEV=CUDA` for NVIDIA or `DEV=ROCM` for AMD. The [ROCm guide](ROCM.md) covers AMD compiler selection, WMMA and FP32 tiling, HIP queues, upstream testing and the [Strix Halo benchmarks](ROCM.md#benchmark-results).

Use `DEV=CUDA:0` to select an ordinal, `DEV=CUDA:PTX` for direct PTX lowering or `DEV=CUDA:NVCC` for NVCC. The [CUDA guide](CUDA.md) covers launch tuning, the persistent compiler cache, external storage, synchronization, the optional Python runtime adapter and the limits of testing on one GPU.

Set `DEBUG=4` to print CUDA C, HIP C++, PTX or WGSL when a kernel is compiled. The compiler queries the device compute capability. On the RTX 2070 Max-Q it targets `compute_75`. Use `webgpu::adapter_name()` to identify the WebGPU device. An explicit CUDA request fails if the backend is unavailable.

On SM 7.5 or newer, CUDA recognizes aligned half-precision matrix products and emits [16 by 8 by 8 Tensor Core operations](src/cuda/mma.cu) with float32 accumulation. The row count must be divisible by 16 and the column and contraction lengths by 8. Use `x.matmul_dtype(&w, DType::F32)` to keep the result in float32. The default returns the promoted input type. Set `TC=0` before compilation to disable half-precision Tensor Core selection. The two paths can round products differently.

## Compare performance with Python tinygrad

Run the [paired benchmark](bench.py) at the repository root with NumPy installed and the target device otherwise idle. It builds a release executable, checks the full output of each workload against this Python checkout and compares warm replay times. Fixed shapes use `TinyJit` in both languages. The changing-width case uses Rust `SymbolicJit` on CPU, Rust `DynamicJit` on GPU and Python `TinyJit`. Use `--check-speed` to fail the command if any Rust median exceeds Python. See [Zen 5 CPU](CPU.md#strix-halo-results), [CUDA](PERFORMANCE.md) and [ROCm](ROCM.md#benchmark-results) for timings and limitations.

```sh
DEV=CPU python -m rust.bench --check-speed
DEV=CUDA python -m rust.bench --check-speed
DEV=KFD+AMD python -m rust.bench --samples 31 --repeats 25 --check-speed
DEV=CUDA python -m rust.bench --repeats 1 half1024 classifier weight_grad
```

The [JIT optimizer](src/jit/opt.rs) shares pure subexpressions and simplifies chains of views before scheduling. CUDA can tile [half](src/cuda/tiled_mma.cu) and [float](src/cuda/tiled_float.cu) matrix products, split large reductions, and select [specialized convolution and softmax kernels](src/gpu/fusion.rs). The Rust scheduler selects specialized CUDA C kernels and general CUDA C or PTX programs. Set `BEAM=2` to time candidate scalar launches and reuse the winner during replay. Python is only needed for the reference side of the comparison.

## Profile a compiled graph

`profile::capture(|| ...)` returns the result and a [kernel profile](src/profile.rs). Add `profile::marker("name")` inside the closure to mark a step. CUDA uses timed stream events. CPU, OpenCL and WebGPU use elapsed host time with device synchronization. Profiling adds synchronization and changes the observed overlap between launches. `Device::synchronize()` is also available outside profiling.

The benchmark warms the compiled graph, checks its first result against a host dot product and times a square half-precision product with float32 accumulation. An optional output prefix writes a Chrome trace and a binary timeline. The latter can be read by `tinygrad.viz.cli.decode_profile`.

```sh
DEV=CUDA cargo run --release --features cuda --example bench_matmul -- 1024 21 target/matmul
TC=0 DEV=CUDA cargo run --release --features cuda --example bench_matmul -- 1024 21 target/scalar
```

## Train on MNIST

The [Rust example](examples/beautiful_mnist.rs) follows [beautiful_mnist.py](../examples/beautiful_mnist.py) with four convolutions, two batch normalization and pooling stages, and a linear classifier. It uses Adam, a fixed seed of 42, and scales pixels to [0, 1]. It samples on the host and uploads one batch at a time. Training uses lazy graphs, and evaluation caches a compiled graph per batch shape, including the final partial batch.

The example reads uncompressed IDX files from `target/mnist` or a directory passed after `--`. These files are ignored by Git. To populate an empty cache with the same dataset used by tinygrad, run the following in Bash.

```bash
set -eo pipefail
mkdir -p target/mnist
for file in train-images-idx3-ubyte train-labels-idx1-ubyte t10k-images-idx3-ubyte t10k-labels-idx1-ubyte; do
  curl -fsSL "https://storage.googleapis.com/cvdf-datasets/mnist/$file.gz" | gzip -dc > "target/mnist/$file"
done
```

The defaults are 70 steps of 512 images and evaluation on all 10,000 test images. The CPU interpreter is intended for smaller checks.

```sh
DEV=CUDA cargo run --release --features cuda --example beautiful_mnist
DEV=CPU BS=1 STEPS=1 EVAL=2 cargo run --release --example beautiful_mnist
```

## Generate text

[The decoder](src/llm/model.rs) loads Llama, Qwen2, Qwen3, Qwen2MoE and Qwen3MoE weights from local GGUF files. The [example](examples/llm.rs) takes the model path, a raw prompt, a token limit and a temperature. The default temperature of zero selects the most likely token. The example caps the context at 4,096 tokens. Use a checkpoint small enough for its expanded half-precision weights to fit on the chosen device.

```sh
mkdir -p target/llm
curl -fLsS 'https://huggingface.co/ggml-org/models/resolve/main/tinyllamas/stories15M-q8_0.gguf?download=true' -o target/llm/stories15M-q8_0.gguf
DEV=CUDA cargo run --release --features cuda --example llm -- target/llm/stories15M-q8_0.gguf "Once upon a time" 24
```

`Transformer::forward` takes a batch of token IDs and a shared start position. It returns logits for the next token. Use `forward_positions` to resume each row at its own cache position. `cached_lengths` reports the valid prefix length for each row. `generate` accepts a single prompt, reuses its common prefix with the last generation and streams token IDs to a callback. `reset` releases the cache.

## Serve a chat model

The [server example](examples/serve.rs) binds to loopback. Pass a GGUF path followed by the optional port and context length. The defaults are 8000 and 4096.

```sh
DEV=CUDA cargo run --release --features cuda,serve --example serve -- target/llm/Qwen3-0.6B-Q8_0.gguf 8000 4096
```

Open [the browser UI](http://127.0.0.1:8000/) or use `GET /v1/models` and `POST /v1/chat/completions`. The latter accepts text messages, generation limits, temperature, tools, and streamed or single responses. Calls are returned to the client as data. No tools run on the server. The HTTP worker queues requests and the model processes one prompt at a time. Keep the example local. It has no authentication or TLS. Only load trusted models and templates.

## API and implementation

```rust
use rustygrad::{Device, Result, Tensor};

fn main() -> Result<()> {
    let device = Device::from_env()?;
    let x = Tensor::eye(3).to(device);
    let y = Tensor::from([[2., 0., -2.]]).to(device);
    let loss = y.matmul(&x).sum();
    let [dx, dy] = loss.gradient([&x, &y]);
    println!("{:?} {:?}", dx.to_vec()?, dy.to_vec()?);
    Ok(())
}
```

| Source | Responsibility |
| --- | --- |
| [tensor.rs](src/tensor.rs), [conv.rs](src/conv.rs) | Construct immutable graphs. Express matrix products, sliding windows, grouped convolution and pooling through views, arithmetic and reductions. |
| [autograd.rs](src/autograd.rs) | Build a reverse graph, accumulating shared paths and summing broadcast gradients back to each input shape. |
| [engine.rs](src/engine.rs), [cstyle.rs](src/cstyle.rs) | Lower graph operations to scalar instructions. Interpret the instructions or emit C for Clang, CUDA or OpenCL. [WebGPU](src/webgpu.rs) uses the [WGSL renderer](src/webgpu/wgsl.rs). |
| [jit.rs](src/jit.rs), [symbolic.rs](src/symbolic.rs) | Export, compile and replay graphs. TinyJit captures CUDA stores in order. Keep changing weights in the input list. A closure captures other weights once per specialization. |
| [multi.rs](src/multi.rs) | Partition or replicate a tensor across devices and combine local reductions. |
| [nn](src/nn.rs), [optimizers](src/nn/optim.rs) | Build layers and update parameters. Use an optimizer's `capture` method for compiled training with reusable moment buffers. |
| [state](src/nn/state.rs), [GGUF](src/llm/gguf.rs) | Read checkpoints and keep packed weights on disk until transfer. |

[The memory planner](src/jit/memory.rs) tracks the last use of each temporary in a compiled graph. It reuses equal-sized buffers on the same device when ownership permits. `Compiled::planned_reuses()` reports the number of assignments. Set `NO_MEMORY_PLANNER=1` before compilation to disable reuse.

Cloning a Rust handle shares its graph. A realized CUDA assignment can update shared storage, including through [supported views](CUDA.md#implementation-and-limits). Use `clone_to(device)` for an independent allocation. `realize()` caches storage while preserving differentiation. `materialize()` starts a fresh leaf. `backward()` returns a separate gradient map for each scalar loss. Use `backward_with()` for an explicit seed. Optimizers replace the handles passed by mutable reference. Preserve their order between steps.

[DType](src/dtype.rs) covers all 17 concrete scalar storage formats. Use `Tensor::from_slice` and `to_vec_as::<T>()` for typed data, `to_vec()` for float32 conversion and `to_bytes()` to preserve storage bits. Shape errors generally panic. Execution and file errors return `Result`.

[SimpleTokenizer](src/llm/tokenizer.rs) reads GGUF metadata or a local Hugging Face tokenizer directory. Use `encode` and `decode` for whole strings. For generated tokens, call `stream_decoder()` once, `push(id)` for each token, then `finish()` to flush an incomplete UTF-8 sequence. [hf_load](src/llm/hf.rs) maps a local Hugging Face checkpoint into a named state dictionary. Use `WeightSource::One` for a tensor or `WeightSource::Stack` for a list of expert tensors. `Transformer::from_state_dict` pairs E4M3 projection weights with their `weight_scale_inv` tensors in 128 by 128 blocks. The standalone [fp8_matmul](src/llm/model/fp8.rs) accepts other block sizes.

## Run an ONNX model

[OnnxRunner](src/nn/onnx.rs) parses the protobuf model directly and executes nodes through Rust tensors. It accepts a file, a byte slice or a byte tensor. Supply a file path for models with external weights. The files must resolve within the model directory. Use trusted models, as the graph can request large allocations or loops and invalid operations can panic.

```rust
use rustygrad::{Device, Result, Tensor, nn::{onnx::OnnxRunner, state::StateDict}};

fn classify(path: &str, images: Tensor) -> Result<StateDict> {
    let runner = OnnxRunner::new(path, Device::from_env()?)?;
    let input = runner.input_names().next().ok_or("expected a model input")?;
    runner.run(&StateDict::from([(input.to_owned(), images)]))
}
```

The [live ONNX tests](tests/onnx.rs) generate local fixtures and use Python ONNX Runtime as an independent reference. The Rust runner itself uses neither Python nor ONNX Runtime.

## Port tinygrad's own stack

The [tiny](src/tiny/mod.rs) module ports tinygrad at commit `cdabdcba` file by file, keeping tinygrad's names and order of operations, so that ugollm-rs can build on rustygrad as ugollm builds on tinygrad. Nothing outside `tiny` uses it yet. The rest of the crate is unchanged.

- **Ported:** UOps, the pattern matcher and symbolic simplification; code generation with the optimizer and BEAM's cache; the C-style (Clang, HIP) and CPU LLVM renderers; the Clang, LLVM and comgr compilers; the ELF loader; and the CPU device.
- **Features:** the code-generation half builds without features. The compilers, ELF loader and CPU device need `rocm` or `clang`.
- **Not yet ported:** the AMD LLVM renderer, the AMD device, the scheduler and the Tensor frontend.
- **Order:** the CPU and AMD backends come first, with every layer they use. The other backends follow: NVIDIA, CUDA, PTX, Metal, Qualcomm, DSP, WebGPU, OpenCL, NIR, x86 and the Python emulator.

Its unit tests run with the others. Its oracle tests compare it with tinygrad and are ignored by default. Each one reads a dump written by the pinned tinygrad, named by an environment variable: `UOP_ORACLE`, `UPAT_ORACLE`, `SYM_ORACLE`, `ALU_ORACLE`, `STAGE_ORACLE`, `CENSUS_ORACLE`, `COMPILE_ORACLE`, `ELF_ORACLE` or `EXEC_ORACLE`. The scripts that write the dumps run under Python outside this repository.

An oracle test whose variable is unset prints `skipped:` and passes, so the `--include-ignored` commands below run them without the dumps.

On gfx1151, with the dumps of four ugollm runs:

- every code-generation stage of 4,228 HIP and 295 CPU kernels matches tinygrad's;
- 3,781 compiled objects are byte-identical and load identically;
- 180 CPU programs leave their buffers as tinygrad's do.

No GPU kernel has run through `tiny` yet.

## Verify

The default commands run Rust tests without a GPU. Activate a Python environment with tinygrad's dependencies, PyTorch, `onnx` and `onnxruntime` before running the live comparisons. The all-features command also requires CUDA, ROCm, OpenCL and Vulkan, FFmpeg with libx265 and the development tools listed above.

```sh
cargo test -- --test-threads=12
cargo test --features cuda -- --test-threads=12
DEV=CPU cargo test --features rocm,serve -- --include-ignored --test-threads=1
cargo test --all-features -- --include-ignored --test-threads=12
RUSTYGRAD_CPU=clang cargo test --features clang -- --include-ignored --test-threads=12
cargo fmt --all --check
cargo clippy --all-targets --all-features -- -D warnings
python -m rust.inventory
```

The [reference tests](tests/parity.rs) invoke the [Python checkout](tests/reference.py) on the corresponding device for CPU, PYTHON, CUDA, ROCm via KFD+AMD and OpenCL. The WebGPU test uses Python CPU as its reference. They compare shapes, seeded values, forward outputs, gradients and optimizer updates. For CPU comparisons alone use `cargo test --test parity -- --ignored --test-threads=12`. [GGUF tests](tests/gguf.rs) compare all 22 quantization formats against the Python CPU implementation. The IQ lookup data is checked in. Regenerate it with `python -m rust.ggml_tables` if the upstream constants change.

## Package for crates.io

Update [Cargo.toml](Cargo.toml), the workspace lockfile and [the crate README](CRATE.md) together. From a clean checkout, inspect the file list, build the archive and run Cargo’s publication checks. The commands below use Bash and Cargo’s default target directory.

```sh
cargo package --list --locked -p rustygrad-rs
cargo package --locked -p rustygrad-rs
cargo publish --dry-run --locked -p rustygrad-rs
version=$(cargo pkgid -p rustygrad-rs | cut -d# -f2 | cut -d@ -f2)
RUSTYGRAD_CPU=clang cargo test --manifest-path "target/package/rustygrad-rs-$version/Cargo.toml" --locked --features clang,serve -- --test-threads=12
```

Cargo copies the license and chat assets from their symlink targets into the archive. Run the ignored Python comparison tests from the repository checkout.

Before publishing, verify that GitHub’s default branch is `main` and that the local commit, remote `main`, release tag and archive’s `.cargo_vcs_info.json` all identify the same commit. Authenticate with `cargo login` if needed. Run `cargo publish --locked -p rustygrad-rs` for the approved release. Check the registry checksum against the archive and test installation from a new project. Published versions cannot be overwritten. See the [Cargo publishing guide](https://doc.rust-lang.org/cargo/reference/publishing.html).
