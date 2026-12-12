# Port inventory

Regenerate from the repository root with `python -m rust.inventory`.

This inventory compares public names with rustdoc, including Rust operators, generator methods and a few explicit name mappings. A related name can have different arguments, defaults, numerical behavior or supported modes. These counts do not measure feature completeness. See [compatibility and gaps](COMPATIBILITY.md) and [the comparison tests](tests/parity.rs) for actual numerical checks.

This report covers the surfaces listed below. It excludes Python special methods, internal IR and rewrite rules, compiler optimizations, device internals, graph scheduling, distributed execution, the visualizer, model code and examples.

## Tensor

Found related Rust names for 254 of 254 Python entries.

### Unmatched

None

### Related names

`T`, `abs`, `acos`, `acosh`, `add`, `all`, `allclose`, `alu`, `any`, `arange`, `argmax`, `argmin`, `argsort`, `as_param`, `asin`, `asinh`, `assign`, `atan`, `atanh`, `avg_pool2d`, `backward`, `batchnorm`, `bfloat16`, `binary_crossentropy`, `binary_crossentropy_logits`, `bitcast`, `bitwise_and`, `bitwise_not`, `bitwise_or`, `bitwise_xor`, `bool`, `call`, `cast`, `cat`, `ceil`, `celu`, `chunk`, `clamp`, `clip`, `clone`, `commit_dtype`, `compile`, `const`, `const_like`, `contiguous`, `contiguous_backward`, `conv2d`, `conv_transpose2d`, `copysign`, `cos`, `cosh`, `cross_entropy`, `cummax`, `cummin`, `cumprod`, `cumsum`, `custom_kernel`, `data`, `decode_hevc_frame`, `detach`, `device`, `diag`, `diagonal`, `div`, `dot`, `double`, `dropout`, `dtype`, `einsum`, `element_size`, `elu`, `empty`, `empty_like`, `eq`, `erf`, `exp`, `exp2`, `expand`, `export`, `eye`, `flatten`, `flip`, `float`, `floor`, `fmod`, `from_blob`, `from_url`, `full`, `full_like`, `gather`, `gelu`, `glorot_uniform`, `gradient`, `half`, `hardsigmoid`, `hardswish`, `hardtanh`, `hash`, `image_conv2d`, `image_dot`, `int`, `interpolate`, `invalids`, `is_floating_point`, `is_param_`, `isclose`, `isfinite`, `isinf`, `isnan`, `item`, `kaiming_normal`, `kaiming_uniform`, `keccak`, `layernorm`, `leaky_relu`, `lerp`, `linear`, `linear_with_externs`, `link`, `linspace`, `log`, `log10`, `log2`, `log_softmax`, `logaddexp`, `logcumsumexp`, `logical_not`, `logsigmoid`, `logsumexp`, `long`, `lshift`, `manual_seed`, `masked_fill`, `masked_select`, `matmul`, `max`, `max_numel`, `max_pool2d`, `max_shape`, `max_unpool2d`, `maximum`, `mean`, `meshgrid`, `min`, `minimum`, `mish`, `mod`, `mul`, `multinomial`, `nbytes`, `ndim`, `ne`, `neg`, `newton_schulz`, `nll_loss`, `nonzero`, `normal`, `normalize`, `numel`, `numpy`, `one_hot`, `ones`, `ones_like`, `pad`, `pad_to`, `permute`, `pow`, `prod`, `qr`, `quick_gelu`, `rand`, `rand_like`, `randint`, `randn`, `randn_like`, `random_bits`, `randperm`, `realize`, `rearrange`, `reciprocal`, `relu`, `relu6`, `repeat`, `repeat_interleave`, `replace`, `reshape`, `rmsnorm`, `roll`, `round`, `rshift`, `rsqrt`, `run`, `scaled_dot_product_attention`, `scaled_uniform`, `scatter`, `scatter_reduce`, `schedule_linear`, `selu`, `sequential`, `shape`, `shard`, `shard_`, `shard_like`, `short`, `shrink`, `shrink_to`, `sigmoid`, `sign`, `silu`, `sin`, `sinh`, `size`, `softmax`, `softmin`, `softplus`, `softsign`, `sort`, `sparse_categorical_crossentropy`, `split`, `sqrt`, `square`, `squeeze`, `stack`, `std`, `std_mean`, `sub`, `sum`, `svd`, `swish`, `tan`, `tanh`, `threefry`, `to`, `to_`, `tolist`, `topk`, `transpose`, `tril`, `triu`, `trunc`, `uand`, `ufix`, `unflatten`, `unfold`, `uniform`, `unsqueeze`, `uprod`, `usum`, `var`, `var_mean`, `view`, `where`, `zeros`, `zeros_like`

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

For ONNX, this check matches quoted operator names in the Rust runner source. It does not test execution or opset coverage.

## ONNX operators

Found related Rust names for 171 of 171 Python entries.

### Unmatched

None

### Related names

`Abs`, `Acos`, `Acosh`, `Adagrad`, `Adam`, `Add`, `AffineGrid`, `And`, `ArgMax`, `ArgMin`, `ArrayFeatureExtractor`, `Asin`, `Asinh`, `Atan`, `Atanh`, `Attention`, `AveragePool`, `BatchNormalization`, `BiasGelu`, `Binarizer`, `BitwiseAnd`, `BitwiseNot`, `BitwiseOr`, `BitwiseXor`, `BlackmanWindow`, `Cast`, `CastLike`, `Ceil`, `Celu`, `CenterCropPad`, `Clip`, `Compress`, `Concat`, `Constant`, `ConstantOfShape`, `Contiguous`, `Conv`, `ConvInteger`, `ConvTranspose`, `Cos`, `Cosh`, `CumSum`, `DepthToSpace`, `DequantizeLinear`, `Div`, `Dropout`, `DynamicQuantizeLinear`, `Einsum`, `Elu`, `EmbedLayerNormalization`, `Equal`, `Erf`, `Exp`, `Expand`, `EyeLike`, `FastGelu`, `Flatten`, `Floor`, `Gather`, `GatherElements`, `GatherND`, `Gelu`, `Gemm`, `GlobalAveragePool`, `GlobalMaxPool`, `Gradient`, `Greater`, `GreaterOrEqual`, `GroupNormalization`, `HammingWindow`, `HannWindow`, `HardSigmoid`, `HardSwish`, `Hardmax`, `Identity`, `If`, `ImageDecoder`, `InstanceNormalization`, `IsInf`, `IsNaN`, `LRN`, `LayerNormalization`, `LeakyRelu`, `Less`, `LessOrEqual`, `Log`, `LogSoftmax`, `LpNormalization`, `MatMul`, `MatMulInteger`, `Max`, `MaxPool`, `MaxUnpool`, `Mean`, `MeanVarianceNormalization`, `Min`, `Mish`, `Mod`, `Momentum`, `Mul`, `Neg`, `NegativeLogLikelihoodLoss`, `NonZero`, `Not`, `OneHot`, `OptionalGetElement`, `OptionalHasElement`, `Or`, `PRelu`, `Pad`, `Pow`, `QLinearAdd`, `QLinearConv`, `QLinearGlobalAveragePool`, `QLinearMatMul`, `QLinearMul`, `QuantizeLinear`, `RMSNormalization`, `Range`, `Reciprocal`, `ReduceL1`, `ReduceL2`, `ReduceLogSum`, `ReduceLogSumExp`, `ReduceMax`, `ReduceMean`, `ReduceMin`, `ReduceProd`, `ReduceSum`, `ReduceSumSquare`, `Relu`, `Reshape`, `Resize`, `RotaryEmbedding`, `Round`, `Scatter`, `ScatterElements`, `ScatterND`, `Selu`, `Shape`, `Shrink`, `Sigmoid`, `Sign`, `Sin`, `Sinh`, `Size`, `SkipLayerNormalization`, `Slice`, `Softmax`, `SoftmaxCrossEntropyLoss`, `Softplus`, `Softsign`, `SpaceToDepth`, `Split`, `Sqrt`, `Squeeze`, `Sub`, `Sum`, `Swish`, `Tan`, `Tanh`, `TensorScatter`, `ThresholdedRelu`, `Tile`, `TopK`, `Transpose`, `Trilu`, `Unsqueeze`, `Upsample`, `Where`, `Xor`

## Runtime modules

Found related Rust names for 6 of 16 Python entries.

### Unmatched

`amd`, `dsp`, `hip`, `metal`, `nv`, `nvme`, `python`, `qcom`, `rdma`, `webgpu`

### Related names

`cl`, `cpu`, `cuda`, `disk`, `npy`, `null`
