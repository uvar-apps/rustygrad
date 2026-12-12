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
for block in m.blk: x,_,_=block(x,(0,),tokens=t)
print(*m.output(m.output_norm(x[:,-1:])).flatten().tolist())
freqs=precompute_freqs_cis(8,3,yarn=YaRNConfig(4,1024,32,1))
x=Tensor.arange(72).reshape(1,2,3,12).float()
print(*apply_rope(x,freqs,True,True).flatten().tolist())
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
