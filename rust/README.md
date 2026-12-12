# rustygrad

This is a native Rust port of training and inference components in this tinygrad checkout. Run the commands below from the repository root. The CPU backend has no runtime dependencies. The optional CUDA backend uses `cudarc` for driver and NVRTC bindings, with Rust generating the kernels. Python is only needed to run the live comparisons.

## Start with XOR

Use a current stable Rust toolchain with the 2024 edition. The first command trains a two-layer network on CPU. The second uses the first visible NVIDIA GPU and requires `nvcc` on PATH at build time and the CUDA driver and NVRTC libraries at runtime.

```sh
cargo run --release --example xor
DEV=CUDA cargo run --release --features cuda --example xor
```

Set `DEBUG=4` to print CUDA C when a kernel is compiled. The compiler queries the device compute capability. On the RTX 2070 Max-Q it targets `compute_75`. An explicit CUDA request fails if the backend is unavailable.

## Train on MNIST

The [Rust example](examples/beautiful_mnist.rs) follows [beautiful_mnist.py](../examples/beautiful_mnist.py) with four convolutions, two batch normalization and pooling stages, and a linear classifier. It uses Adam, a fixed seed of 42, and scales pixels to [0, 1]. It samples on the host and uploads one batch at a time. Training uses lazy graphs, and evaluation replays a captured graph for complete batches.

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
| [engine.rs](src/engine.rs), [cuda.rs](src/cuda.rs) | Fuse a reduction with its input expressions, lower views to indices, interpret on CPU or generate CUDA C and cache compiled functions. |
| [jit.rs](src/jit.rs) | Capture a pure closure once. Replay on new buffers with the same shapes and devices. Weights captured by the closure stay fixed. Pass changing weights as inputs. |
| [rng.rs](src/rng.rs), [nn.rs](src/nn.rs) | Generate a seeded Threefry stream, build layers and update parameters with SGD or Adam. |

Cloning a tensor shares its graph. `realize()` caches storage while preserving differentiation. `materialize()` starts a fresh leaf sharing that storage. `backward()` returns a separate gradient map for each scalar loss. Use `backward_with()` for an explicit seed. Optimizers replace the parameters you pass by mutable reference. Drop the gradient map after each step.

This port supports concrete shapes, boolean masks, CPU and one CUDA device. [DType](src/dtype.rs) covers all 17 concrete scalar storage formats, including both 16-bit and all four 8-bit floats. Use `Tensor::from_slice` and `to_vec_as::<T>()` for typed data, `to_vec()` for float32 conversion and `to_bytes()` to preserve the stored bits. Shape errors panic and execution errors return `Result`. Weak scalar types, general indexing, symbolic shapes, other devices, multi-GPU execution, kernel search, and the broader Python model and operator libraries remain to be ported.

## Verify

```sh
cargo test -- --test-threads=12
cargo test --features cuda -- --include-ignored --test-threads=12
cargo fmt --all --check
cargo clippy --all-targets --all-features -- -D warnings
```

The second command includes opt-in tests that invoke `python` from PATH and compare Rust results with [the Python reference](tests/reference.py) on the corresponding device. They check seeded random values exactly and compare shapes, forward values, gradients and Adam updates with float32 tolerances. For the CPU comparison alone, use `cargo test --test parity -- --ignored --test-threads=12`.
