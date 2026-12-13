# Rust GPU benchmarks

The `rust/` crate provides a native Rust tensor API, compiler and GPU runtimes. This page covers single-device CUDA and ROCm.

## Run the port

Run the XOR training example from the repository root with the command for your GPU.

```sh
DEV=CUDA cargo run --release --features cuda --example xor
DEV=ROCM cargo run --release --features rocm --example xor
```

## Capture a variable-width graph

Use `DynamicJit` for a fixed set of operations whose sizes or slice offsets change. Rust compiles the kernels once at capture. Each call binds sizes, plans storage and launches the kernels. Use `SymbolicJit` if Rust control flow depends on the input sizes or the graph writes through views. That API keeps a separate schedule for each set of bindings.

--8<-- "rust/SYMBOLIC.md:dynamic-example"

## Reproduce the CUDA benchmarks

Activate a Python environment with NumPy and keep the GPU otherwise idle. The benchmark builds the Rust executable in release mode and checks the output against this checkout of Python tinygrad.

```sh
DEV=CUDA python -m rust.bench --check-speed
DEV=CUDA python -m rust.bench --check-speed --repeats 1
```

The fixed-shape cases use `TinyJit` in both languages. The symbolic case compares Rust `DynamicJit` with Python `TinyJit` and checks all four widths. Both implementations use the same inputs and ten warmup calls. Measurements include host dispatch and GPU execution. Compilation, input transfers and result readback are outside the timed region.

--8<-- "rust/PERFORMANCE.md:cuda-results"

## Reproduce the ROCm benchmarks

Use a working ROCm installation with HIPRTC and rocBLAS. Python uses the KFD interface to the AMD device or its HIP backend. Rust uses HIP in both runs. Repeat with `--repeats 1` to measure a synchronization after every call.

```sh
DEV=KFD+AMD python -m rust.bench --samples 31 --repeats 25 --check-speed
DEV=HIP python -m rust.bench --samples 31 --repeats 25 --check-speed
```

--8<-- "rust/ROCM.md:rocm-results"

## Validation and limits

The native tests include comparisons with Python for attention, statistics, argmax and convolution. Run the symbolic suite with the reference Python environment active.

```sh
cargo test --features cuda --test symbolic -- --include-ignored --test-threads=12
cargo test --features rocm --test symbolic -- --include-ignored --test-threads=1
```

The timing comparison covers the listed workloads on one GPU per platform. Compiler differences remain in symbolic simplification, kernel formation and schedule search. Dynamic capture supports a subset of tensor operations and excludes custom kernels, mutations, dropout and attention masks.

The checkout includes the full compiler comparison in `rust/SYMBOLIC.md`, the ROCm configuration and validation commands in `rust/ROCM.md`, earlier CUDA measurements in `rust/PERFORMANCE.md`, sanitizer and test results in `rust/VALIDATION.md` and feature limits in `rust/COMPATIBILITY.md`.
