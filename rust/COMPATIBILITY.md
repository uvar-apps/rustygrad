# Compatibility with the Python checkout

The Rust API uses ownership, explicit options and typed return values. The [inventory](COVERAGE.md) finds related public names by inspecting Python and rustdoc. It cannot verify default values, supported arguments, compiler output or device behavior. The test suites below exercise selected cases. The Python tree remains the reference implementation.

## What the tests exercise

| Area | Examples checked | Important limits |
| --- | --- | --- |
| [Tensor graphs](tests/core.rs) | Broadcasting, views, batched products, grouped convolution, reductions, gradient accumulation and finite differences | Assigning replaces a Rust handle. Other handles that shared the old graph retain it. Python indexing syntax and assignment through arbitrary views differ. |
| [Dtypes](tests/dtype.rs) | All concrete storage types, promotion pairs, bitcasts, mixed precision, Threefry, SHA-3, integer extremes | Weak type handling covers scalar literals. General weak-expression range analysis, pointer, vector and image types remain incomplete. |
| [Movement and indexing](tests/indexing.rs) | Gather, scatter, sorting, top-k and cumulative operations | Some implementations use dense masks or pairwise comparisons and can require quadratic work or storage. |
| [Linear algebra](tests/linalg.rs) | Einstein summation, named-axis rearrangement, QR, SVD and packed convolution | The image path uses four-channel packing on ordinary buffers. Device-specific texture optimizations remain outstanding. |
| [Layers, training and sampling](tests/parity.rs) | Convolution and transposed convolution, normalization, LSTM, embeddings, attention, losses, gradients and optimizer updates | Constructor defaults and available options vary. The tests do not exhaust combinations of padding, dtype, layout, training mode, dropout and masks. |
| [Graph execution](tests/core.rs) | Export, typed input binding, JIT, bounded shape reuse and compiled training | Each concrete input shape gets its own cached program. Full symbolic IR, automatic mutation capture, upstream rewrite passes, tensor-core scheduling, search and graph-level memory planning remain incomplete. |
| [Sharding](tests/multi.rs) | CPU partitions, CPU and CUDA in either order, reductions, matrix products, gradients and replay | Equal partitions only. Some views gather first. Each GPU backend selects one physical device. Separate GPUs, peer transfers, network collectives and distributed training remain unverified. |
| [Checkpoint interchange](tests/state.rs) | Safetensor round trips with Python, ZIP and TAR, PyTorch tensor dictionaries, indexed disk reads, NumPy files | PyTorch support covers common ZIP and legacy inline storage encodings. It excludes arbitrary Python objects and older TAR storage. Disk storage supports contiguous range reads and explicit file writes. |
| [GGUF](tests/gguf.rs) | Version 3 split files, malformed offsets, partitioning and all upstream quantized block formats | The file reader also accepts version 2. Specialized fused quantized matrix kernels remain outstanding. |
| [Tokenization](tests/tokenizer.rs) | BPE on multilingual text, special tokens, incremental UTF-8 decoding, Hugging Face and GGUF vocabulary metadata | All 17 preset names are compared with Python on one corpus. Differences in Unicode versions, regular expression limits and untested vocabulary entries remain possible. The loader reads chat templates as text. |
| [Hugging Face weights](tests/hf.rs) | Indexed and single safetensors, stacked experts, inverse scales, aligned bitcasts and device partitions | Local directories only. Index entries refer to files in the checkpoint directory. The loader stages bytes on the host. |
| [Transformer inference](tests/model.rs) | Grouped-query attention, Q/K normalization, rotary embeddings, YaRN, sliding window, shared-position batches, prefix reuse and sampling | The GGUF decoder targets dense Llama, Qwen2 and Qwen3. CUDA text generation was compared with Python on stories15M Q8_0 and Qwen3-0.6B Q8_0. The model materializes half-precision weights and rebuilds its KV prefix when extending it. Mixture-of-experts execution, recurrent blocks, per-row positions, speculative decoding, chat rendering and model serving remain outstanding. |
| [HEVC](tests/hevc.rs) | Five display-order frames, padding and JIT replay against a generated FFmpeg reference | Requires the optional feature. FFmpeg manages reference pictures. The decoder uses CPU or NVIDIA CUVID with host staging for 8-bit 4:2:0. It cannot consume tinygrad's opaque NV hardware state. |

## Runtime scope

The CPU interpreter, optional Clang compiler, CUDA and OpenCL execute arithmetic. NPY uses host arrays and CPU execution. DISK provides file-backed views. NULL schedules work without producing readable data. CUDA and OpenCL on the same NVIDIA card exercise separate driver interfaces. CUDA does not exercise tinygrad's direct NV userspace driver.

The [runtime inventory](COVERAGE.md#runtime-modules) lists unmatched backends. The upstream compiler pipeline, hardware drivers, profiling and visualization tools, framework integration, ONNX runner, language model families, server and most examples and benchmarks still have unported functionality. The Rust tests do not run the complete Python suite against Rust.
