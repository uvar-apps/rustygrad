# rustygrad

Rustygrad is a native Rust port of [tinygrad](https://github.com/tinygrad/tinygrad) for lazy tensor computation, automatic differentiation, training and inference. The default CPU backend runs without Python or a GPU toolkit.

Version 0.3.0 adds persistent worker threads and AVX-512 kernels for matrix multiplication and grouped convolution to the optional Clang backend. See the [CPU guide and Strix Halo benchmarks](https://github.com/uvar-apps/rustygrad/blob/main/rust/CPU.md).

## Differentiate a tensor

Add the package to your project’s `Cargo.toml`. The library name is `rustygrad`.

```toml
[dependencies]
rustygrad = { package = "rustygrad-rs", version = "0.3.0" }
```

For a sum of squares, the derivative of each term is twice its input. Reading the gradient with `to_vec()` evaluates the graph.

```rust
use rustygrad::{Result, Tensor};

fn main() -> Result<()> {
    let x = Tensor::from([1., 2., 3.]);
    let loss = x.square().sum();
    let [dx] = loss.gradient([&x]);
    assert_eq!(dx.to_vec()?, [2., 4., 6.]);
    Ok(())
}
```

## Optional features

For compiled CPU execution, add `features = ["clang"]` to the dependency above and run `RUSTYGRAD_CPU=clang cargo run --release`. The backend detects AVX-512F and F16C at runtime on x86-64. Other CPUs use general Clang kernels. Set `RAYON_NUM_THREADS` before starting the process to tune parallelism.

To run the example on NVIDIA hardware, add `features = ["cuda"]` to the dependency above and append `.to(rustygrad::Device::Cuda)` to the construction of `x`. For AMD, use `features = ["rocm"]` and `rustygrad::Device::Rocm`.

| Feature | Backend or capability | Requirements |
| --- | --- | --- |
| [`cuda`](https://github.com/uvar-apps/rustygrad/blob/main/rust/CUDA.md) | NVIDIA GPU kernels and graphs | CUDA toolkit with `nvcc` on PATH, NVRTC and NVIDIA driver |
| [`rocm`](https://github.com/uvar-apps/rustygrad/blob/main/rust/ROCM.md) | AMD GPU kernels and graphs | Linux, HIP, HIPRTC and rocBLAS |
| [`clang`](https://github.com/uvar-apps/rustygrad/blob/main/rust/CPU.md) | Parallel compiled CPU kernels | Clang on PATH and shared library support |
| `opencl` | OpenCL C kernels | OpenCL loader and GPU driver with fp64 support |
| `webgpu` | WGSL kernels | Vulkan driver |
| `serve` | Local chat server and streaming API | A trusted model checkpoint |
| `hevc` | HEVC decoding to NV12 | FFmpeg development libraries, pkg-config and libclang |

See the [examples and build guide](https://github.com/uvar-apps/rustygrad/blob/main/rust/README.md), [symbolic execution guide](https://github.com/uvar-apps/rustygrad/blob/main/rust/SYMBOLIC.md) and [benchmarks](https://github.com/uvar-apps/rustygrad/blob/main/rust/PERFORMANCE.md). The port is in progress. Check the [compatibility notes](https://github.com/uvar-apps/rustygrad/blob/main/rust/COMPATIBILITY.md) for supported operations and limitations.

## License

MIT. The package includes license notices for the [GGML](https://github.com/ggml-org/ggml) quantization tables and the [markdown-it](https://github.com/markdown-it/markdown-it) browser bundle under `assets/`.
