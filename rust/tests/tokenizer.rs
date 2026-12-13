use rustygrad::{Result, llm::tokenizer::SimpleTokenizer};
use serde_json::{Value, json};
use std::{fs, process::Command};

#[test]
fn vocab_files_and_partial_utf8() -> Result<()> {
    let kv = serde_json::from_value(json!({
        "tokenizer.ggml.tokens":["a","b","ab","<|im_end|>","<s>","!","<","s",">"],
        "tokenizer.ggml.token_type":[1,1,1,3,2,4,1,1,1],
        "tokenizer.ggml.pre":"llama3","tokenizer.ggml.bos_token_id":4,
        "tokenizer.ggml.eos_token_id":5,"tokenizer.ggml.add_bos_token":false,
        "tokenizer.chat_template":"gguf"
    }))?;
    let tok = SimpleTokenizer::from_gguf_kv(&kv)?;
    assert_eq!(tok.encode("<s>aba<|im_end|>!")?, [4, 2, 0, 3, 5]);
    assert_eq!(tok.encode_ordinary("<s>aba")?, [6, 7, 8, 2, 0]);
    assert_eq!(tok.bos_id, Some(4));
    assert!(tok.is_end(3) && tok.is_end(5) && !tok.is_end(4) && !tok.add_bos);
    assert_eq!(tok.chat_template.as_deref(), Some("gguf"));
    assert!(tok.encode("x").is_err() && tok.decode(&[13]).is_err());
    let tmp = tempfile::tempdir()?;
    for (file, v) in [
        ("config.json", json!({"eos_token_id":[4,5,6]})),
        (
            "tokenizer.json",
            json!({"added_tokens":[{"id":3,"content":"<s>"}],
            "model":{"vocab":{"<s>":3,"â":0,"Ĥ":1,"¬":2}}}),
        ),
        (
            "tokenizer_config.json",
            json!({"bos_token":"<s>","chat_template":"config"}),
        ),
    ] {
        fs::write(tmp.path().join(file), v.to_string())?;
    }
    fs::write(tmp.path().join("chat_template.jinja"), "template")?;
    let tok = SimpleTokenizer::from_hf(tmp.path(), "qwen35")?;
    assert_eq!(tok.chat_template.as_deref(), Some("template"));
    assert_eq!(tok.bos_id, Some(3));
    assert!((4..=6).all(|id| tok.is_end(id)));
    assert_eq!(tok.encode("<s>€")?, [3, 0, 1, 2]);
    let mut dec = tok.stream_decoder();
    assert_eq!(dec.push(0)?, "");
    assert_eq!(dec.push(1)?, "");
    assert_eq!(dec.push(2)?, "€");
    assert_eq!(dec.push(1)?, "�");
    assert_eq!(dec.push(0)?, "");
    assert_eq!(dec.finish(), "�");
    assert_eq!(dec.finish(), "");
    Ok(())
}

#[test]
#[ignore = "compares BPE merges, Unicode splits and special tokens with Python tinygrad"]
fn python_tokenizer() -> Result<()> {
    let output=Command::new("python").current_dir(concat!(env!("CARGO_MANIFEST_DIR"),"/.."))
    .args(["-c",r#"
from tinygrad.llm.tokenizer import SimpleTokenizer
import json
text = "I'm  ABcD, we're!!/\r\n 世界4猫aスシ١٢٣٤  2356890 e\u0301 x❤😄\t\tЯ!THAT's\n <|im_end|><s> .foo🥺  "
bs = [*range(33,127), *range(161,173), *range(174,256)]
alphabet = {b:chr(b) for b in bs} | {b:chr(i+256) for i,b in enumerate(x for x in range(256) if x not in bs)}
normal = {v:k for k,v in alphabet.items()}
raw = ''.join(alphabet[x] for x in text.encode())
for size in range(2,6):
  for i in range(len(raw)+1-size): normal.setdefault(raw[i:i+size],len(normal))
special = {'<|im_end|>':9000, '<s>':9001}
presets = ['llama3','llama-v3','llama-bpe','qwen2','qwen35','qwen35moe','qwen4','olmo','kimi-k2','tekken','glm4','gpt-4o',
           'minimax-m2','inkling2','joyai-llm','deepseek-v3','bailingmoe2']
print(json.dumps([text,list(normal.items()),list(special.items()),{p:SimpleTokenizer(normal,special,p).encode(text) for p in presets}]))
"#]).output()?;
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let data: Value = serde_json::from_slice(&output.stdout)?;
    let text = data[0].as_str().unwrap();
    let normal: Vec<(String, u32)> = serde_json::from_value(data[1].clone())?;
    let special: Vec<(String, u32)> = serde_json::from_value(data[2].clone())?;
    for (preset, expected) in data[3].as_object().unwrap() {
        let tok = SimpleTokenizer::new(normal.clone(), special.clone(), preset)?;
        let ids = tok.encode(text)?;
        assert_eq!(json!(ids), *expected, "{preset}");
        assert_eq!(tok.decode(&ids)?, text);
        let mut decode = tok.stream_decoder();
        let mut streamed = String::new();
        for id in ids {
            streamed.push_str(&decode.push(id)?);
        }
        streamed.push_str(&decode.finish());
        assert_eq!(streamed, text);
    }
    Ok(())
}

#[test]
fn llama_scored_pieces_and_byte_fallback() -> Result<()> {
    let metadata = serde_json::from_value(json!({
        "tokenizer.ggml.model":"llama",
        "tokenizer.ggml.tokens":["▁","a","b","ab","▁a","<0xC3>","<0xA9>","<s>"],
        "tokenizer.ggml.token_type":[1,1,1,1,1,6,6,3],
        "tokenizer.ggml.scores":[0.,0.,0.,-2.,-1.,0.,0.,0.],
        "tokenizer.ggml.bos_token_id":7
    }))?;
    let tok = SimpleTokenizer::from_gguf_kv(&metadata)?;
    assert_eq!(tok.encode("abé")?, [4, 2, 5, 6]);
    assert_eq!(tok.decode(&[7, 4, 2, 5, 6])?, "<s> abé");
    Ok(())
}
