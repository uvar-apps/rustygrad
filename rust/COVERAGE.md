# Port inventory

Regenerate from the repository root with `python -m rust.inventory`.

This inventory compares public names with rustdoc, including Rust operators, generator methods and a few explicit name mappings. A related name can have different arguments, defaults, numerical behavior or supported modes. These counts do not measure feature completeness. See [the comparison tests](tests/parity.rs) for actual numerical checks.

This report covers the surfaces listed below. It excludes Python special methods, internal IR and rewrite rules, compiler optimizations, device internals, graph scheduling, distributed execution, the visualizer, model code and examples.

## Tensor

Found related Rust names for 207 of 254 Python entries.

### Unmatched

`alu`, `as_param`, `assign`, `call`, `clone`, `commit_dtype`, `compile`, `const`, `const_like`, `contiguous`, `contiguous_backward`, `copysign`, `custom_kernel`, `decode_hevc_frame`, `einsum`, `empty`, `empty_like`, `export`, `from_blob`, `hash`, `image_conv2d`, `image_dot`, `invalids`, `is_param_`, `keccak`, `linear_with_externs`, `link`, `max_numel`, `max_shape`, `numpy`, `qr`, `random_bits`, `rearrange`, `replace`, `run`, `schedule_linear`, `sequential`, `shard`, `shard_`, `shard_like`, `svd`, `threefry`, `to_`, `uand`, `ufix`, `uprod`, `usum`

### Related names

`T`, `abs`, `acos`, `acosh`, `add`, `all`, `allclose`, `any`, `arange`, `argmax`, `argmin`, `argsort`, `asin`, `asinh`, `atan`, `atanh`, `avg_pool2d`, `backward`, `batchnorm`, `bfloat16`, `binary_crossentropy`, `binary_crossentropy_logits`, `bitcast`, `bitwise_and`, `bitwise_not`, `bitwise_or`, `bitwise_xor`, `bool`, `cast`, `cat`, `ceil`, `celu`, `chunk`, `clamp`, `clip`, `conv2d`, `conv_transpose2d`, `cos`, `cosh`, `cross_entropy`, `cummax`, `cummin`, `cumprod`, `cumsum`, `data`, `detach`, `device`, `diag`, `diagonal`, `div`, `dot`, `double`, `dropout`, `dtype`, `element_size`, `elu`, `eq`, `erf`, `exp`, `exp2`, `expand`, `eye`, `flatten`, `flip`, `float`, `floor`, `fmod`, `from_url`, `full`, `full_like`, `gather`, `gelu`, `glorot_uniform`, `gradient`, `half`, `hardsigmoid`, `hardswish`, `hardtanh`, `int`, `interpolate`, `is_floating_point`, `isclose`, `isfinite`, `isinf`, `isnan`, `item`, `kaiming_normal`, `kaiming_uniform`, `layernorm`, `leaky_relu`, `lerp`, `linear`, `linspace`, `log`, `log10`, `log2`, `log_softmax`, `logaddexp`, `logcumsumexp`, `logical_not`, `logsigmoid`, `logsumexp`, `long`, `lshift`, `manual_seed`, `masked_fill`, `masked_select`, `matmul`, `max`, `max_pool2d`, `max_unpool2d`, `maximum`, `mean`, `meshgrid`, `min`, `minimum`, `mish`, `mod`, `mul`, `multinomial`, `nbytes`, `ndim`, `ne`, `neg`, `newton_schulz`, `nll_loss`, `nonzero`, `normal`, `normalize`, `numel`, `one_hot`, `ones`, `ones_like`, `pad`, `pad_to`, `permute`, `pow`, `prod`, `quick_gelu`, `rand`, `rand_like`, `randint`, `randn`, `randn_like`, `randperm`, `realize`, `reciprocal`, `relu`, `relu6`, `repeat`, `repeat_interleave`, `reshape`, `rmsnorm`, `roll`, `round`, `rshift`, `rsqrt`, `scaled_dot_product_attention`, `scaled_uniform`, `scatter`, `scatter_reduce`, `selu`, `shape`, `short`, `shrink`, `shrink_to`, `sigmoid`, `sign`, `silu`, `sin`, `sinh`, `size`, `softmax`, `softmin`, `softplus`, `softsign`, `sort`, `sparse_categorical_crossentropy`, `split`, `sqrt`, `square`, `squeeze`, `stack`, `std`, `std_mean`, `sub`, `sum`, `swish`, `tan`, `tanh`, `to`, `tolist`, `topk`, `transpose`, `tril`, `triu`, `trunc`, `unflatten`, `unfold`, `uniform`, `unsqueeze`, `var`, `var_mean`, `view`, `where`, `zeros`, `zeros_like`

## Neural network layers

Found related Rust names for 15 of 15 Python entries.

### Unmatched

None

### Related names

`BatchNorm`, `BatchNorm2d`, `BatchNorm3d`, `Conv1d`, `Conv2d`, `ConvTranspose1d`, `ConvTranspose2d`, `Embedding`, `GroupNorm`, `InstanceNorm`, `LSTMCell`, `LayerNorm`, `LayerNorm2d`, `Linear`, `RMSNorm`

## Optimizers

Found related Rust names for 8 of 8 Python entries.

### Unmatched

None

### Related names

`Adam`, `AdamW`, `LAMB`, `LARS`, `Muon`, `Optimizer`, `OptimizerGroup`, `SGD`

## State

Found related Rust names for 10 of 11 Python entries.

### Unmatched

`torch_load`

### Related names

`TensorIO`, `accept_filename`, `get_parameters`, `get_state_dict`, `load_state_dict`, `safe_load`, `safe_load_metadata`, `safe_save`, `tar_extract`, `zip_extract`

## Datasets

Found related Rust names for 2 of 2 Python entries.

### Unmatched

None

### Related names

`cifar`, `mnist`

## Runtime modules

Found related Rust names for 2 of 16 Python entries.

### Unmatched

`amd`, `cl`, `disk`, `dsp`, `hip`, `metal`, `npy`, `null`, `nv`, `nvme`, `python`, `qcom`, `rdma`, `webgpu`

### Related names

`cpu`, `cuda`
