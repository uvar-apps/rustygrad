# Native symbolic execution on CUDA and ROCm

For a fixed graph whose sizes change, use `DynamicJit`. Its capture closure runs once. Rust lowers shape expressions and view strides into GPU launch arguments, compiles the kernels during capture and keeps their driver handles. Each call checks its bindings and sizes the buffers and grids for those values. The Rust executable has no Python dependency.

## Example

<!-- --8<-- [start:dynamic-example] -->

The following graph returns row means and the gradient of their sum. It accepts any width from 1 through 4096.

```rust
use rustygrad::{DType, Device, DynamicJit, InputSpec, Result, Tensor, Variable};

fn main() -> Result<()> {
    let device = Device::from_env()?;
    let width = Variable::new("width", 1, 4096);
    let spec = InputSpec::new([2.into(), width.dim()], DType::F32, device);
    let graph = DynamicJit::capture([spec], |[x]| {
        let mean = x.mean(&[1], false);
        let [dx] = mean.gradient([&x]);
        [mean, dx]
    })?;

    for n in [1, 37, 4096] {
        let x = Tensor::ones([2, n]).to(device);
        let [mean, dx] = graph.run([&x])?;
        assert_eq!(mean.to_vec()?, [1., 1.]);
        assert_eq!(dx.shape(), [2, n]);
        assert!((dx.to_vec()?[0] - 1. / n as f32).abs() < 1e-6);
    }
    Ok(())
}
```

<!-- --8<-- [end:dynamic-example] -->

Set `DEV=CUDA` and build with feature `cuda`, or set `DEV=ROCM` and build with feature `rocm`. The [integration tests](tests/symbolic.rs) also show slice offsets that vary independently of the input shape, multi-input matrix products, convolution, attention and prebound replay.

## Choose a capture API

| API | When to use it | What is reused |
| --- | --- | --- |
| `TinyJit::capture` | A fixed input specification and the ordinary `Tensor` API | A compiled schedule and its allocation plan |
| `SymbolicJit::new` | A closure that uses concrete sizes, branches in Rust, writes through views or needs ordinary `Tensor` operations | A schedule per binding tuple. GPU scalar kernels with matching code share a driver function. Specialized kernels and graph structure can differ across bindings. |
| `DynamicJit::capture` | A fixed expression over `SymbolicTensor` values on one local CUDA or ROCm device | One graph and one set of functions across bindings. `run` and `run_with` resolve parameters and plan storage per call. `bind` returns a `Compiled` for repeated `Tensor::run` calls with that binding. |

A bare `Variable` binds to its input dimension. The binder can invert addition, subtraction and multiplication by a known nonzero value. Use `Bindings::new([offset.bind(i)?])` and `run_with` for independent parameters or ambiguous constraints such as floor division. Conflicting values, unbound variables, invalid ranges, incompatible reshapes, negative dimensions and arithmetic overflow return errors. As with ordinary `Tensor`, invalid static operation arguments such as an out-of-range axis can panic during graph construction.

`Dim` supports checked nonnegative arithmetic, floor division and remainder by constants, ceiling division, minimum and maximum. Use `length.dim() - k` for an endpoint relative to the end of an axis. Bounds are conservative when operands share variables. A single-capture graph needs fixed rank, dtype and device. Broadcasting requires equal dimension expressions or a literal singleton axis. Mathematically equivalent expressions can still need an explicit reshape. Changing a singleton value in a variable alone cannot introduce a new broadcast.

## Compiler comparison

| Python reference | Native Rust coverage | Remaining differences |
| --- | --- | --- |
| [Symbolic simplification](../tinygrad/uop/symbolic.py) and [division rules](../tinygrad/uop/divandmod.py) | [Checked dimensions](src/symbolic.rs), interval bounds, shape constraints, structural sharing of equal indices, [integer and movement simplification](src/jit/opt.rs) | No general signed symbolic UOp algebra, predicate solver, full weak-type inference or complete set of conditional rewrites |
| [Kernel formation](../tinygrad/codegen/rangeify.py) | [Native lowering](src/engine.rs), view fusion, staged broadcasts, split reductions and [single-use reduction consumers](src/jit/fuse.rs) | The schedule uses explicit kernel boundaries and selected fusion rules. General range splitting, arbitrary store dependencies and multi-output fusion differ. |
| [Schedule search](../tinygrad/codegen/opt/search.py) | [CUDA and HIP event measurements](src/gpu/search.rs) for thread counts, reduction strategies and aligned FP32 vector widths. Specialized fixed-shape matrix, convolution and softmax schedules. | No general search over arbitrary axis splits, swaps, padding, local-memory layouts or Tensor Core choices. Single-capture symbolic graphs use the general CUDA C renderer and skip these fixed-shape schedules. |
| [JIT](../tinygrad/engine/jit.py) and [symbolic runtime tests](../test/runtime/test_symbolic_ops.py) | [Dynamic graphs](src/symbolic/graph.rs) support pointwise operations, views, concatenation, reshapes, casts, row-preserving bitcasts, reductions, statistics, argmax, batched matmul, fixed-filter convolution, unmasked attention and [reverse mode](src/symbolic/graph/gradient.rs). | Dynamic capture excludes arbitrary Tensor methods, custom kernels, mutations, random effects, dropout and attention masks. Explicit parameters and pointers must fit the 4 KiB argument budget. No general Python JIT serialization or CUDA graph capture. |
| [Memory planning](../tinygrad/codegen/memory.py) | The [planner](src/jit/memory.rs) shares whole equal-size allocations after their last use, including dynamically bound programs | No shared-arena suballocation. Overlapping window gradients expand one contribution per tap and can create large graphs. |

## Verification

Run from the repository root with the reference Python environment active.

```sh
cargo test --features cuda --test symbolic -- --include-ignored --test-threads=12
NOOPT=1 NO_MEMORY_PLANNER=1 cargo test --features cuda --test symbolic -- --include-ignored --test-threads=12
DEV=CUDA python -m rust.bench --check-speed symbolic
cargo test --features rocm --test symbolic -- --include-ignored --test-threads=1
DEV=KFD+AMD python -m rust.bench --check-speed symbolic
OMP_NUM_THREADS=1 DEV=CUDA python -m pytest -n12 -q test/runtime/test_symbolic_{jit,ops,tensor}.py
```

The Rust suite runs native kernels and invokes the unmodified Python checkout as a numerical reference in one test. The last command runs Python's own tests. A pass there establishes the reference baseline only. These checks cover selected behavior and cannot certify full compiler equivalence.
