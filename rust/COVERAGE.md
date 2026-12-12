# Port inventory

Regenerate from the repository root with `python -m rust.inventory`.

This inventory compares public names with rustdoc, including Rust operators, generator methods and a few explicit name mappings. A related name can have different arguments, defaults, numerical behavior or supported modes. These counts do not measure feature completeness. See [the comparison tests](tests/parity.rs) for actual numerical checks.

This report covers the surfaces listed below. It excludes Python special methods, internal IR and rewrite rules, compiler optimizations, device internals, graph scheduling, distributed execution, the visualizer, model code and examples.

## Tensor

Found related Rust names for 229 of 254 Python entries.

### Unmatched

`alu`, `as_param`, `call`, `clone`, `commit_dtype`, `compile`, `const`, `decode_hevc_frame`, `export`, `from_blob`, `image_conv2d`, `image_dot`, `invalids`, `is_param_`, `linear_with_externs`, `link`, `max_numel`, `max_shape`, `numpy`, `run`, `schedule_linear`, `shard`, `shard_`, `shard_like`, `ufix`

### Related names

`T`, `abs`, `acos`, `acosh`, `add`, `all`, `allclose`, `any`, `arange`, `argmax`, `argmin`, `argsort`, `asin`, `asinh`, `assign`, `atan`, `atanh`, `avg_pool2d`, `backward`, `batchnorm`, `bfloat16`, `binary_crossentropy`, `binary_crossentropy_logits`, `bitcast`, `bitwise_and`, `bitwise_not`, `bitwise_or`, `bitwise_xor`, `bool`, `cast`, `cat`, `ceil`, `celu`, `chunk`, `clamp`, `clip`, `const_like`, `contiguous`, `contiguous_backward`, `conv2d`, `conv_transpose2d`, `copysign`, `cos`, `cosh`, `cross_entropy`, `cummax`, `cummin`, `cumprod`, `cumsum`, `custom_kernel`, `data`, `detach`, `device`, `diag`, `diagonal`, `div`, `dot`, `double`, `dropout`, `dtype`, `einsum`, `element_size`, `elu`, `empty`, `empty_like`, `eq`, `erf`, `exp`, `exp2`, `expand`, `eye`, `flatten`, `flip`, `float`, `floor`, `fmod`, `from_url`, `full`, `full_like`, `gather`, `gelu`, `glorot_uniform`, `gradient`, `half`, `hardsigmoid`, `hardswish`, `hardtanh`, `hash`, `int`, `interpolate`, `is_floating_point`, `isclose`, `isfinite`, `isinf`, `isnan`, `item`, `kaiming_normal`, `kaiming_uniform`, `keccak`, `layernorm`, `leaky_relu`, `lerp`, `linear`, `linspace`, `log`, `log10`, `log2`, `log_softmax`, `logaddexp`, `logcumsumexp`, `logical_not`, `logsigmoid`, `logsumexp`, `long`, `lshift`, `manual_seed`, `masked_fill`, `masked_select`, `matmul`, `max`, `max_pool2d`, `max_unpool2d`, `maximum`, `mean`, `meshgrid`, `min`, `minimum`, `mish`, `mod`, `mul`, `multinomial`, `nbytes`, `ndim`, `ne`, `neg`, `newton_schulz`, `nll_loss`, `nonzero`, `normal`, `normalize`, `numel`, `one_hot`, `ones`, `ones_like`, `pad`, `pad_to`, `permute`, `pow`, `prod`, `qr`, `quick_gelu`, `rand`, `rand_like`, `randint`, `randn`, `randn_like`, `random_bits`, `randperm`, `realize`, `rearrange`, `reciprocal`, `relu`, `relu6`, `repeat`, `repeat_interleave`, `replace`, `reshape`, `rmsnorm`, `roll`, `round`, `rshift`, `rsqrt`, `scaled_dot_product_attention`, `scaled_uniform`, `scatter`, `scatter_reduce`, `selu`, `sequential`, `shape`, `short`, `shrink`, `shrink_to`, `sigmoid`, `sign`, `silu`, `sin`, `sinh`, `size`, `softmax`, `softmin`, `softplus`, `softsign`, `sort`, `sparse_categorical_crossentropy`, `split`, `sqrt`, `square`, `squeeze`, `stack`, `std`, `std_mean`, `sub`, `sum`, `svd`, `swish`, `tan`, `tanh`, `threefry`, `to`, `to_`, `tolist`, `topk`, `transpose`, `tril`, `triu`, `trunc`, `uand`, `unflatten`, `unfold`, `uniform`, `unsqueeze`, `uprod`, `usum`, `var`, `var_mean`, `view`, `where`, `zeros`, `zeros_like`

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

Found related Rust names for 11 of 11 Python entries.

### Unmatched

None

### Related names

`TensorIO`, `accept_filename`, `get_parameters`, `get_state_dict`, `load_state_dict`, `safe_load`, `safe_load_metadata`, `safe_save`, `tar_extract`, `torch_load`, `zip_extract`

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
