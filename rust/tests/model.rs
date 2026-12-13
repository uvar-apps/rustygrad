use rustygrad::{
    Device, Generator, Result, Tensor,
    llm::model::{Transformer, TransformerConfig, YarnConfig, apply_rope, precompute_freqs_cis},
    nn::state::{StateDict, safe_load},
};
use std::process::Command;

fn config() -> TransformerConfig {
    TransformerConfig {
        num_blocks: 1,
        dim: 8,
        hidden_dim: 16,
        experts: None,
        n_heads: 2,
        n_kv_heads: 1,
        head_dim: 4,
        norm_eps: 1e-5,
        vocab_size: 15,
        max_context: 8,
        rope_theta: 10000.,
        rope_dim: 4,
        rope_interleave: false,
        yarn: None,
        sliding_window: 3,
        logit_softcap: 0.,
    }
}
fn devices() -> Vec<Device> {
    vec![
        Device::Cpu,
        #[cfg(feature = "cuda")]
        Device::Cuda,
        #[cfg(feature = "rocm")]
        Device::Rocm,
        #[cfg(feature = "opencl")]
        Device::Cl,
        #[cfg(feature = "webgpu")]
        Device::WebGpu,
    ]
}
fn close(x: &[f32], reference: &[f32], tol: f32) {
    assert_eq!(x.len(), reference.len());
    for (i, (&v, &r)) in x.iter().zip(reference).enumerate() {
        assert!(
            (v - r).abs() <= tol * (1. + r.abs()),
            "index {i}: {v} vs {r}"
        );
    }
}

#[test]
fn cache_and_generation() -> Result<()> {
    for device in devices() {
        let mut rng = Generator::new(53);
        let mut state = StateDict::new();
        for (name, m, n) in [
            ("token_embd", 15, 8),
            ("blk.0.attn_q", 8, 8),
            ("blk.0.attn_k", 4, 8),
            ("blk.0.attn_v", 4, 8),
            ("blk.0.attn_output", 8, 8),
            ("blk.0.ffn_up", 16, 8),
            ("blk.0.ffn_gate", 16, 8),
            ("blk.0.ffn_down", 8, 16),
        ] {
            state.insert(
                format!("{name}.weight"),
                rng.uniform([m, n], -0.5, 0.5).to(device),
            );
        }
        for name in ["output_norm", "blk.0.attn_norm", "blk.0.ffn_norm"] {
            state.insert(format!("{name}.weight"), Tensor::ones([8]).to(device));
        }
        let mut single = Transformer::from_state_dict(config(), state.clone())?;
        let mut model = Transformer::from_state_dict(config(), state)?;
        let ids = Tensor::from_slice(&[1i32, 2, 3, 4, 5, 6, 7, 8], [2, 4]);
        let all = model.forward(&ids, 0)?.to_vec()?;
        assert_eq!(model.cached_len(), 4);
        assert!(model.forward(&ids, 5).is_err());
        assert!(model.forward(&ids.narrow(0, 0, 1), 3).is_err());
        assert_eq!(model.cached_len(), 4);
        close(
            &model.forward(&ids.narrow(1, 2, 2), 2)?.to_vec()?,
            &all,
            1e-5,
        );
        model.reset();
        assert_eq!(model.cached_len(), 0);
        model.forward(&ids.narrow(1, 0, 3), 0)?;
        close(
            &model.forward(&ids.narrow(1, 3, 1), 3)?.to_vec()?,
            &all,
            1e-5,
        );
        // Rewrite the first row's suffix while resetting the second row.
        let next = Tensor::from_slice(&[2i32, 9, 10, 3], [2, 2]);
        let batched = model.forward_positions(&next, &[3, 0])?.to_vec()?;
        assert_eq!(model.cached_lengths(), &[5, 2]);
        assert_eq!(model.cached_len(), 5);
        for (row, prefix) in [vec![1i32, 2, 3, 2, 9], vec![10, 3]].iter().enumerate() {
            let independent = single.forward(&Tensor::from_slice(prefix, [1, prefix.len()]), 0)?;
            close(
                &batched[15 * row..15 * (row + 1)],
                &independent.to_vec()?,
                1e-5,
            );
        }
        // Padding is not valid cached history.
        assert!(model.forward_positions(&next, &[1, 3]).is_err());
        assert!(model.forward_positions(&next, &[1, 2, 3]).is_err());
        assert!(model.forward_positions(&next, &[]).is_err());
        assert_eq!(model.cached_lengths(), &[5, 2]);
        model.reset();
        assert!(model.cached_lengths().is_empty());
        let mut sample = |chunk, temp| -> Result<Vec<u32>> {
            let mut out = vec![];
            model.generate(
                &[1, 2, 3, 4],
                chunk,
                4,
                temp,
                &mut Generator::new(42),
                |id| {
                    out.push(id);
                    Ok(out.len() < 3)
                },
            )?;
            assert_eq!(out.len(), 3);
            Ok(out)
        };
        for temp in [0., 0.85] {
            assert_eq!(sample(4, temp)?, sample(1, temp)?);
        }
        assert_eq!(model.get_start_pos(&[1, 2, 3, 4]), 3);
        assert_eq!(model.get_start_pos(&[1, 2, 4, 5]), 2);
        model.reset();
        assert_eq!(model.get_start_pos(&[1, 2, 3, 4]), 0);
        let mut n = 0;
        model.generate(&[1; 7], 3, 8, 0., &mut rng, |_| {
            n += 1;
            Ok(true)
        })?;
        assert_eq!(n, 1);
        assert!(
            model
                .generate(&[15], 1, 1, 0., &mut rng, |_| Ok(true))
                .is_err()
        );
    }
    Ok(())
}

#[test]
#[ignore = "compares logits, partial RoPE and YaRN scaling with Python tinygrad"]
fn python_transformer() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let file = tmp.path().join("model.safetensors");
    let output=Command::new("python").current_dir(concat!(env!("CARGO_MANIFEST_DIR"),"/.."))
    .env("DEV","CPU").env("DEBUG","0").args(["-c",r#"
from tinygrad.llm.model import TransformerConfig, Transformer, precompute_freqs_cis, apply_rope, YaRNConfig
from tinygrad import Tensor, nn
import sys
Tensor.manual_seed(43)
c=TransformerConfig(1,8,16,2,1,1e-5,15,4,10000,4,4,max_context=8,qk_norm=4,qkv_bias=True,sliding_window=3)
m=Transformer(c)
sd=nn.state.get_state_dict(m)
nn.state.safe_save(sd,sys.argv[1])
t=Tensor([[1,2,3,4],[5,6,7,8]])
x=m.token_embd(t).float()
for block in m.blk: x,_,_=block(x,(0,0),tokens=t)
print(*m.output(m.output_norm(x[:,-1:])).flatten().tolist())
freqs=precompute_freqs_cis(8,3,yarn=YaRNConfig(4,1024,32,1))
x=Tensor.arange(72).reshape(1,2,3,12).float()
print(*apply_rope(x,freqs,True,True).flatten().tolist())
t=Tensor([[8],[4]])
x=m.token_embd(t).float()
for block in m.blk: x,_,_=block(x,(4,2),tokens=t)
print(*m.output(m.output_norm(x[:,-1:])).flatten().tolist())
"#]).arg(&file).output()?;
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let raw = String::from_utf8(output.stdout)?;
    let refs: Vec<Vec<f32>> = raw
        .lines()
        .map(|l| l.split_whitespace().map(|x| x.parse().unwrap()).collect())
        .collect();
    let weights = safe_load(file)?;
    for d in devices() {
        let state = weights.iter().map(|(k, w)| (k.clone(), w.to(d))).collect();
        let mut model = Transformer::from_state_dict(config(), state)?;
        let tokens = Tensor::from_slice(&[1i32, 2, 3, 4, 5, 6, 7, 8], [2, 4]);
        close(&model.forward(&tokens, 0)?.to_vec()?, &refs[0], 2e-4);
        let next = Tensor::from_slice(&[8i32, 4], [2, 1]);
        close(
            &model.forward_positions(&next, &[4, 2])?.to_vec()?,
            &refs[2],
            2e-4,
        );
        let yarn = YarnConfig {
            factor: 4.,
            orig_ctx_len: 1024,
            beta_fast: 32.,
            beta_slow: 1.,
            mscale: None,
        };
        let freqs = precompute_freqs_cis(8, 3, 10000., d, Some(yarn));
        let x = Tensor::arange(72).float().reshape([1, 2, 3, 12]).to(d);
        close(
            &apply_rope(&x, &freqs, true, true).to_vec()?,
            &refs[1],
            2e-5,
        );
    }
    Ok(())
}

fn expert_config(grouped: bool) -> Result<TransformerConfig> {
    use serde_json::json;
    let meta = serde_json::from_value(json!({
        "general.architecture":"qwen3moe",
        "qwen3moe.embedding_length":8,"qwen3moe.attention.head_count":2,
        "qwen3moe.attention.head_count_kv":1,"qwen3moe.attention.layer_norm_rms_epsilon":1e-5,
        "qwen3moe.context_length":8,"qwen3moe.block_count":1,"qwen3moe.attention.sliding_window":3,
        "tokenizer.ggml.tokens":vec!["";15],
        "qwen3moe.expert_count":4,"qwen3moe.expert_used_count":2,
        "qwen3moe.expert_feed_forward_length":12,"qwen3moe.expert_weights_scale":1.25,
        "qwen3moe.expert_group_count":if grouped {2} else {0},
        "qwen3moe.expert_group_used_count":if grouped {1} else {0},
        "qwen3moe.expert_shared_feed_forward_length":if grouped {7} else {0},
        "qwen3moe.expert_gating_func":if grouped {2} else {1},
    }))?;
    TransformerConfig::from_metadata(&meta, None)
}

#[test]
#[ignore = "compares routed FFN, shared experts and next-token logits with Python tinygrad"]
fn python_moe() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let file = tmp.path().join("weights.safetensors");
    for grouped in [false, true] {
        let output=Command::new("python").current_dir(concat!(env!("CARGO_MANIFEST_DIR"),"/.."))
        .env("DEV","CPU").env("DEBUG","0").args(["-c",r#"
from tinygrad.llm.model import TransformerConfig, Transformer, ExpertGating
from tinygrad import Tensor, nn
import sys
Tensor.manual_seed(743)
grouped=bool(int(sys.argv[2]))
c=TransformerConfig(1,8,12,2,1,1e-5,15,4,10000,4,4,max_context=8,qk_norm=4,qkv_bias=True,sliding_window=3,
  num_experts=4,num_experts_per_tok=2, norm_topk_prob=True,
  expert_gating_func=ExpertGating.SIGMOID if grouped else ExpertGating.SOFTMAX,
  shared_expert_dim=7 if grouped else 0,expert_bias=grouped,expert_proj_bias=grouped,
  expert_group_count=2 if grouped else 0, expert_group_used=int(grouped),routed_scaling_factor=1.25,expert_gate_up=not grouped)
m=Transformer(c)
sd=nn.state.get_state_dict(m)
for k,v in sd.items():
  if ('ffn' in k and 'norm' not in k) or 'exp_probs' in k:
    w=Tensor.rand(*v.shape)*0.8-0.4
    v.replace(w.half().float() if grouped else w)
nn.state.safe_save({k:v.half() if grouped and '_exps.weight' in k else v for k,v in sd.items()},sys.argv[1])
t=Tensor([[1,2,3,4],[5,6,7,8]])
x=m.token_embd(t).float()
for block in m.blk: x,_,_=block(x,(0,),tokens=t)
print(*m.output(m.output_norm(x[:,-1:])).flatten().tolist())
"#]).arg(&file).arg(if grouped {"1"}else{"0"}).output()?;
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let expect = String::from_utf8(output.stdout)?
            .split_whitespace()
            .map(str::parse)
            .collect::<std::result::Result<Vec<f32>, _>>()?;
        let sd = safe_load(&file)?;
        for d in devices() {
            let weights = sd.iter().map(|(k, v)| (k.clone(), v.to(d))).collect();
            let mut model = Transformer::from_state_dict(expert_config(grouped)?, weights)?;
            let tokens = Tensor::from_slice(&[1i32, 2, 3, 4, 5, 6, 7, 8], [2, 4]);
            let logits = model.forward(&tokens, 0)?;
            close(&logits.to_vec()?, &expect, 3e-4);
            close(
                &model.forward(&tokens.narrow(1, 3, 1), 3)?.to_vec()?,
                &expect,
                3e-4,
            );
        }
    }
    Ok(())
}
