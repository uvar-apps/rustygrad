//! Dense and mixture-of-experts transformer inference. Weights follow the GGUF tensor names in
//! tinygrad/llm/model.py. Each call commits its new KV prefix only after all
//! layers and the final projection have executed successfully.
mod expert_dot;
mod fp8;
mod moe;
use super::gguf::{Metadata, gguf_load};
use crate::{
    Attention, Device, Generator, Result, Tensor,
    nn::state::{Source, StateDict},
};
use fp8::Projection;
pub use fp8::fp8_matmul;
use moe::FeedForward;
pub use moe::{ExpertConfig, ExpertGating};
use serde_json::Value;

#[derive(Clone, Copy, Debug)]
pub struct YarnConfig {
    pub factor: f32,
    pub orig_ctx_len: usize,
    pub beta_fast: f32,
    pub beta_slow: f32,
    pub mscale: Option<f32>,
}

pub fn precompute_freqs_cis(
    dim: usize,
    end: usize,
    theta: f32,
    device: Device,
    yarn: Option<YarnConfig>,
) -> Tensor {
    assert!(dim > 0 && dim.is_multiple_of(2));
    let half = dim / 2;
    let i = Tensor::indices(half, device).float();
    let mut freqs = i.scalar(theta).pow(&(&i / half as f32)).reciprocal();
    let mut concentration = 1.;
    if let Some(y) = yarn.filter(|y| y.factor > 1.) {
        if y.mscale.is_none() {
            concentration += 0.1 * y.factor.ln();
        }
        let boundary = |beta: f32| {
            half as f32 * (y.orig_ctx_len as f32 / (beta * std::f32::consts::TAU)).ln() / theta.ln()
        };
        let low = boundary(y.beta_fast).floor().max(0.);
        let high = boundary(y.beta_slow).ceil().min(dim as f32 - 1.);
        let interp = 1. - ((&i - low) / (high - low).max(0.001)).clamp(0., 1.);
        freqs = &freqs * &interp + (&freqs / y.factor) * (1. - interp);
    }
    let angles = Tensor::indices(end, device).float().unsqueeze(1) * freqs.unsqueeze(0);
    Tensor::cat(
        &[
            &(angles.cos() * concentration),
            &(angles.sin() * concentration),
        ],
        -1,
    )
}

/// Rotate leading or trailing channels in either adjacent-pair or split-half order.
pub fn apply_rope(x: &Tensor, freqs: &Tensor, interleaved: bool, last: bool) -> Tensor {
    let n = freqs.size(-1);
    let width = x.size(-1);
    assert!(n > 0 && n <= width && n.is_multiple_of(2));
    let xrot = x.narrow(-1, if last { width - n } else { 0 }, n);
    let reorder = |t: &Tensor, a, b| {
        let mut shape = t.shape().to_vec();
        shape.pop();
        shape.extend([a, b]);
        t.reshape(shape).t().reshape(t.shape())
    };
    let xrot = if interleaved {
        reorder(&xrot, n / 2, 2)
    } else {
        xrot
    };
    let freqs = freqs.unsqueeze(-3);
    let (cos, sin) = (freqs.narrow(-1, 0, n / 2), freqs.narrow(-1, n / 2, n / 2));
    let (a, b) = (xrot.narrow(-1, 0, n / 2), xrot.narrow(-1, n / 2, n / 2));
    let rotated = Tensor::cat(&[&(&a * &cos - &b * &sin), &(&b * cos + &a * sin)], -1);
    let rotated = if interleaved {
        reorder(&rotated, 2, n / 2)
    } else {
        rotated
    };
    if n == width {
        rotated
    } else if last {
        Tensor::cat(&[&x.narrow(-1, 0, width - n), &rotated], -1)
    } else {
        Tensor::cat(&[&rotated, &x.narrow(-1, n, width - n)], -1)
    }
}

#[derive(Clone, Debug)]
pub struct TransformerConfig {
    pub num_blocks: usize,
    pub dim: usize,
    pub hidden_dim: usize,
    pub experts: Option<ExpertConfig>,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub norm_eps: f32,
    pub vocab_size: usize,
    pub max_context: usize,
    pub rope_theta: f32,
    pub rope_dim: usize,
    pub rope_interleave: bool,
    pub yarn: Option<YarnConfig>,
    pub sliding_window: usize,
    pub logit_softcap: f32,
}

impl TransformerConfig {
    pub fn from_metadata(kv: &Metadata, max_context: Option<usize>) -> Result<Self> {
        let arch = kv
            .get("general.architecture")
            .and_then(Value::as_str)
            .ok_or("missing architecture")?;
        if !matches!(arch, "llama" | "qwen2" | "qwen3" | "qwen2moe" | "qwen3moe") {
            return Err(format!("unsupported transformer architecture {arch}").into());
        }
        let field = |key: &str| kv.get(&format!("{arch}.{key}"));
        let integer = |key: &str| -> Option<usize> { field(key)?.as_u64()?.try_into().ok() };
        let number = |key: &str| Some(field(key)?.as_f64()? as f32);
        let required =
            |key: &str| integer(key).ok_or_else(|| format!("missing or invalid {arch}.{key}"));
        let dim = required("embedding_length")?;
        let n_heads = required("attention.head_count")?;
        let head_dim = integer("attention.key_length")
            .unwrap_or(dim.checked_div(n_heads).ok_or("empty attention")?);
        let rope_dim = integer("rope.dimension_count").unwrap_or(head_dim);
        let context = required("context_length")?;
        let yarn = match field("rope.scaling.type").and_then(Value::as_str) {
            Some("yarn") => Some(YarnConfig {
                factor: number("rope.scaling.factor").ok_or("missing YaRN scaling factor")?,
                orig_ctx_len: integer("rope.scaling.original_context_length").unwrap_or(context),
                beta_fast: number("rope.scaling.yarn_beta_fast").unwrap_or(32.),
                beta_slow: number("rope.scaling.yarn_beta_slow").unwrap_or(1.),
                mscale: None,
            }),
            None | Some("none") => None,
            Some(mode) => return Err(format!("unsupported RoPE scaling {mode}").into()),
        };
        if integer("attention.value_length").unwrap_or(head_dim) != head_dim {
            return Err("expected equal key and value widths".into());
        }
        let count = integer("expert_count").unwrap_or(0);
        let hidden_dim = integer("feed_forward_length")
            .or_else(|| integer("expert_feed_forward_length"))
            .ok_or("missing feed forward length")?;
        let experts = if count == 0 {
            if arch.ends_with("moe") {
                return Err("missing expert count".into());
            }
            None
        } else {
            let width = integer("expert_feed_forward_length").unwrap_or(hidden_dim);
            let default_shared = integer("expert_shared_count")
                .unwrap_or(0)
                .checked_mul(width)
                .ok_or("shared width overflow")?;
            Some(ExpertConfig {
                count,
                width,
                used: required("expert_used_count")?,
                shared_width: integer("expert_shared_feed_forward_length")
                    .unwrap_or(default_shared),
                dense_blocks: integer("leading_dense_block_count").unwrap_or(0),
                normalize: field("expert_weights_norm")
                    .and_then(Value::as_bool)
                    .unwrap_or(arch == "qwen3moe"),
                scale: number("expert_weights_scale").unwrap_or(1.),
                gating: match integer("expert_gating_func").unwrap_or(1) {
                    1 => ExpertGating::Softmax,
                    2 => ExpertGating::Sigmoid,
                    3 => ExpertGating::SoftmaxWeight,
                    4 => ExpertGating::SqrtSoftplus,
                    _ => return Err("unknown expert gating function".into()),
                },
                groups: integer("expert_group_count").unwrap_or(0),
                groups_used: integer("expert_group_used_count").unwrap_or(0),
            })
        };
        Ok(Self {
            dim,
            n_heads,
            head_dim,
            rope_dim,
            yarn,
            num_blocks: required("block_count")?,
            hidden_dim,
            experts,
            n_kv_heads: integer("attention.head_count_kv").unwrap_or(n_heads),
            norm_eps: number("attention.layer_norm_rms_epsilon").ok_or("missing RMS epsilon")?,
            vocab_size: kv
                .get("tokenizer.ggml.tokens")
                .and_then(Value::as_array)
                .ok_or("missing vocabulary")?
                .len(),
            max_context: max_context.unwrap_or(context).min(context),
            rope_theta: number("rope.freq_base").unwrap_or(10000.),
            rope_interleave: arch == "llama",
            sliding_window: integer("attention.sliding_window").unwrap_or(0),
            logit_softcap: number("final_logit_softcapping").unwrap_or(0.),
        })
    }
}

struct Block {
    attn_norm: Tensor,
    q: Projection,
    k: Projection,
    v: Projection,
    out: Projection,
    q_norm: Option<Tensor>,
    k_norm: Option<Tensor>,
    ffn_norm: Tensor,
    ffn: FeedForward,
}
struct Kv {
    key: Tensor,
    value: Tensor,
}

pub struct Transformer {
    config: TransformerConfig,
    embedding: Tensor,
    output_norm: Tensor,
    output: Projection,
    blocks: Vec<Block>,
    freqs: Tensor,
    cache: Vec<Kv>,
    lengths: Vec<usize>,
    cached_tokens: Vec<u32>,
}

fn take(weights: &mut StateDict, key: String, shape: &[usize]) -> Result<Tensor> {
    let w = weights
        .remove(&key)
        .ok_or_else(|| format!("missing weight {key}"))?;
    if w.shape() != shape || !w.is_floating_point() {
        return Err(format!(
            "invalid weight {key}: {:?} {:?}, expected floating {shape:?}",
            w.shape(),
            w.dtype()
        )
        .into());
    }
    w.materialize()
}
fn projection(
    weights: &mut StateDict,
    key: &str,
    input: usize,
    output: usize,
) -> Result<Projection> {
    let weight = take(weights, format!("{key}.weight"), &[output, input])?;
    let bias_key = format!("{key}.bias");
    let bias = if weights.contains_key(&bias_key) {
        Some(take(weights, bias_key, &[output])?)
    } else {
        None
    };
    let inverse = fp8::load_scale(weights, key, &weight)?;
    Ok(Projection {
        weight,
        bias,
        inverse,
    })
}

impl Transformer {
    pub fn from_gguf(
        source: impl Source,
        device: Device,
        max_context: Option<usize>,
    ) -> Result<(Self, Metadata)> {
        let (kv, mut weights) = gguf_load(source, device)?;
        let config = TransformerConfig::from_metadata(&kv, max_context)?;
        for w in weights.values_mut() {
            if w.is_floating_point() {
                *w = w.half();
            }
        }
        Ok((Self::from_state_dict(config, weights)?, kv))
    }
    pub fn from_state_dict(config: TransformerConfig, mut weights: StateDict) -> Result<Self> {
        let c = &config;
        let (d, h, n, k) = (c.dim, c.hidden_dim, c.n_heads, c.n_kv_heads);
        if [
            d,
            h,
            n,
            k,
            c.head_dim,
            c.num_blocks,
            c.vocab_size,
            c.max_context,
            c.rope_dim,
        ]
        .contains(&0)
            || !n.is_multiple_of(k)
            || c.rope_dim > c.head_dim
            || !c.rope_dim.is_multiple_of(2)
            || c.vocab_size > i32::MAX as usize
            || c.max_context > i32::MAX as usize
            || c.rope_theta <= 0.
            || c.norm_eps <= 0.
        {
            return Err("invalid transformer configuration".into());
        }
        let qdim = n.checked_mul(c.head_dim).ok_or("attention size overflow")?;
        let kdim = k * c.head_dim;
        let embedding = take(&mut weights, "token_embd.weight".into(), &[c.vocab_size, d])?;
        let device = embedding.device();
        if weights.values().any(|w| w.device() != device) {
            return Err("weights must share a device".into());
        }
        let output_norm = take(&mut weights, "output_norm.weight".into(), &[d])?;
        let output = if weights.contains_key("output.weight") {
            projection(&mut weights, "output", d, c.vocab_size)?
        } else {
            Projection {
                weight: embedding.clone(),
                inverse: None,
                bias: None,
            }
        };
        let mut blocks = Vec::new();
        for i in 0..c.num_blocks {
            let key = |name: &str| format!("blk.{i}.{name}");
            let (q_norm, k_norm) = if weights.contains_key(&key("attn_q_norm.weight")) {
                (
                    Some(take(
                        &mut weights,
                        key("attn_q_norm.weight"),
                        &[c.head_dim],
                    )?),
                    Some(take(
                        &mut weights,
                        key("attn_k_norm.weight"),
                        &[c.head_dim],
                    )?),
                )
            } else {
                (None, None)
            };
            blocks.push(Block {
                attn_norm: take(&mut weights, key("attn_norm.weight"), &[d])?,
                q: projection(&mut weights, &key("attn_q"), d, qdim)?,
                k: projection(&mut weights, &key("attn_k"), d, kdim)?,
                v: projection(&mut weights, &key("attn_v"), d, kdim)?,
                out: projection(&mut weights, &key("attn_output"), qdim, d)?,
                q_norm,
                k_norm,
                ffn_norm: take(&mut weights, key("ffn_norm.weight"), &[d])?,
                ffn: FeedForward::load(&mut weights, c, i)?,
            });
        }
        let freqs = precompute_freqs_cis(c.rope_dim, c.max_context, c.rope_theta, device, c.yarn)
            .materialize()?;
        Ok(Self {
            config,
            embedding,
            output_norm,
            output,
            blocks,
            freqs,
            cache: vec![],
            lengths: vec![],
            cached_tokens: vec![],
        })
    }
    pub fn config(&self) -> &TransformerConfig {
        &self.config
    }
    pub fn reset(&mut self) {
        self.cache.clear();
        self.lengths.clear();
        self.cached_tokens.clear();
    }
    /// Number of valid keys per batch row. Padding is excluded.
    pub fn cached_lengths(&self) -> &[usize] {
        &self.lengths
    }
    /// Width of the cache, including any right padding for shorter rows.
    pub fn cached_len(&self) -> usize {
        self.cache.first().map_or(0, |kv| kv.key.size(2))
    }

    /// Return next-token logits [batch, vocab] for an integer [batch, time] input.
    /// Starting within the current prefix discards the cached suffix.
    pub fn forward(&mut self, tokens: &Tensor, start: usize) -> Result<Tensor> {
        self.forward_positions(tokens, &[start])
    }

    /// Continue from a common position, or choose a separate position for
    /// each row. A row starting at zero ignores that row's previous cache.
    pub fn forward_positions(&mut self, tokens: &Tensor, starts: &[usize]) -> Result<Tensor> {
        let logits = self.forward_impl(tokens, starts)?;
        self.cached_tokens.clear();
        Ok(logits)
    }

    fn forward_impl(&mut self, tokens: &Tensor, starts: &[usize]) -> Result<Tensor> {
        let c = &self.config;
        let device = self.embedding.device();
        let &[batch, time] = tokens.shape() else {
            return Err("expected [batch,time] token IDs".into());
        };
        let start = starts
            .iter()
            .copied()
            .max()
            .ok_or("empty start positions")?;
        if !tokens.dtype().is_int()
            || batch == 0
            || time == 0
            || (starts.len() != 1 && starts.len() != batch)
            || start > self.cached_len()
            || time > c.max_context - start
            || (start > 0
                && (self.lengths.len() != batch
                    || self
                        .lengths
                        .iter()
                        .enumerate()
                        .any(|(i, &len)| starts[i % starts.len()] > len)))
            || tokens.numel() > i32::MAX as usize
        {
            return Err("invalid token batch or cache position".into());
        }
        let mut x = self
            .embedding
            .lookup(&tokens.to(device))
            .float()
            .materialize()?;
        let total = start + time;
        let keys = Tensor::indices(total, device);
        // For unequal prefixes, build one table of absolute query positions
        // and one gather map for all K/V writes across all layers.
        let mixed = if starts.iter().all(|&s| s == start) {
            None
        } else {
            let offsets = Tensor::from_slice(
                &starts.iter().map(|&s| s as i32).collect::<Vec<_>>(),
                [batch, 1],
            )
            .to(device);
            let positions = &offsets + Tensor::indices(time, device);
            let local = &keys - &offsets;
            let width = keys.constant(crate::Scalar::Int(time as i128));
            let valid = local
                .greater_equal(&keys.scalar(0.))
                .bitwise_and(&local.less(&width));
            let index = Tensor::indices(batch, device).unsqueeze(1) * width + local;
            let writes = valid.where_cond(&index, &keys.scalar(-1.)).materialize()?;
            let old = keys
                .less(&offsets)
                .reshape([batch, 1, total, 1])
                .materialize()?;
            Some((positions.materialize()?, writes, old))
        };
        let freqs = match &mixed {
            None => self.freqs.narrow(0, start, time),
            Some((positions, _, _)) => self.freqs.lookup(positions).materialize()?,
        };
        let mask = if time == 1 && c.sliding_window == 0 && mixed.is_none() {
            None
        } else {
            let rows = match &mixed {
                None => keys.narrow(0, start, time).unsqueeze(1),
                Some((positions, _, _)) => positions.reshape([batch, 1, time, 1]),
            };
            let causal = keys.less_equal(&rows);
            Some(if c.sliding_window == 0 {
                causal
            } else {
                causal.bitwise_and(&keys.greater(&(&rows - rows.scalar(c.sliding_window as f32))))
            })
        };
        let mut cache = Vec::new();
        let norm = |t: &Tensor, w: &Tensor| t.rmsnorm(&[-1], c.norm_eps) * w;
        for (i, block) in self.blocks.iter().enumerate() {
            let z = norm(&x, &block.attn_norm).materialize()?;
            let heads = |proj: &Projection, count: usize| {
                proj.forward(&z)
                    .reshape([batch, time, count, c.head_dim])
                    .transpose(1, 2)
            };
            let rotate = |mut v: Tensor, w: &Option<Tensor>| {
                if let Some(w) = w {
                    v = norm(&v, w);
                }
                apply_rope(&v, &freqs, c.rope_interleave, false)
            };
            let q = rotate(heads(&block.q, c.n_heads), &block.q_norm).materialize()?;
            let k = rotate(heads(&block.k, c.n_kv_heads), &block.k_norm);
            let v = heads(&block.v, c.n_kv_heads);
            let append = |x: Tensor, prev: fn(&Kv) -> &Tensor| {
                let x = x.half();
                if let Some((_, writes, old)) = &mixed {
                    let fresh = x
                        .transpose(1, 2)
                        .reshape([batch * time, c.n_kv_heads, c.head_dim])
                        .lookup(writes)
                        .transpose(1, 2);
                    let prefix = prev(&self.cache[i]).narrow(2, 0, start).pad(&[
                        (0, 0),
                        (0, 0),
                        (0, time),
                        (0, 0),
                    ]);
                    old.where_cond(&prefix, &fresh).materialize()
                } else if start == 0 {
                    x.materialize()
                } else {
                    Tensor::cat(&[&prev(&self.cache[i]).narrow(2, 0, start), &x], 2).materialize()
                }
            };
            let key = append(k, |p| &p.key)?;
            let value = append(v, |p| &p.value)?;
            let attn = q
                .scaled_dot_product_attention(
                    &key,
                    &value,
                    Attention {
                        mask: mask.as_ref(),
                        enable_gqa: true,
                        ..Default::default()
                    },
                )
                .transpose(1, 2)
                .reshape([batch, time, c.n_heads * c.head_dim])
                .materialize()?;
            cache.push(Kv { key, value });
            x = (x + block.out.forward(&attn)).materialize()?;
            let h = norm(&x, &block.ffn_norm).materialize()?;
            x = (x + block.ffn.forward(&h)?).materialize()?;
        }
        let mut logits = self
            .output
            .forward(&norm(&x.select(1, -1), &self.output_norm));
        if c.logit_softcap > 0. {
            logits = (logits / c.logit_softcap).tanh() * c.logit_softcap;
        }
        let logits = logits.materialize()?;
        self.cache = cache;
        self.lengths = (0..batch)
            .map(|i| starts[i % starts.len()] + time)
            .collect();
        Ok(logits)
    }

    /// The last token must be evaluated to produce the next distribution.
    pub fn get_start_pos(&self, prompt: &[u32]) -> usize {
        self.cached_tokens
            .iter()
            .zip(prompt)
            .take(prompt.len().saturating_sub(1))
            .take_while(|(a, b)| a == b)
            .count()
    }

    /// Prefill from a single prompt in chunks, then emit each new token until
    /// the callback returns false or the requested number of tokens is reached.
    pub fn generate(
        &mut self,
        prompt: &[u32],
        chunk: usize,
        limit: usize,
        temperature: f32,
        rng: &mut Generator,
        mut emit: impl FnMut(u32) -> Result<bool>,
    ) -> Result<()> {
        if prompt.is_empty()
            || prompt.len() > self.config.max_context
            || chunk == 0
            || prompt
                .iter()
                .any(|&id| id as usize >= self.config.vocab_size)
            || !temperature.is_finite()
            || temperature < 0.
        {
            return Err("invalid generation parameters".into());
        }
        if limit == 0 {
            return Ok(());
        }
        let mut pos = self.get_start_pos(prompt);
        let mut input = &prompt[pos..];
        let mut next;
        for _ in 0..limit.min(self.config.max_context - prompt.len()) {
            let mut logits = None;
            for ids in input.chunks(chunk) {
                logits = Some(self.forward_impl(&Tensor::from_slice(ids, [1, ids.len()]), &[pos])?);
                self.cached_tokens.truncate(pos);
                self.cached_tokens.extend_from_slice(ids);
                pos += ids.len();
            }
            let mut scores = logits.unwrap();
            if temperature > 0. {
                let u = rng.rand_like(&scores).clamp(1e-12, 1.);
                scores = scores / temperature.max(1e-12) - (-u.log()).log();
            }
            let id = scores.argmax(Some(-1), false).to_vec_as::<u32>()?[0];
            if !emit(id)? {
                break;
            }
            next = [id];
            input = &next;
        }
        Ok(())
    }
}
