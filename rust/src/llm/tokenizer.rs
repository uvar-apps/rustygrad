//! Byte-pair encoding with the pre-tokenization presets in tinygrad/llm/tokenizer.py.
use super::gguf::Metadata;
use crate::Result;
use regex::Regex;
use serde_json::Value;
use std::{collections::HashMap, fs, path::Path};

enum Segmentation {
    BytePair {
        words: fancy_regex::Regex,
        pre_split: Option<Regex>,
    },
    Llama {
        scores: Vec<f32>,
        byte_ids: HashMap<u8, u32>,
        add_space: bool,
    },
}

pub struct SimpleTokenizer {
    normal: HashMap<Vec<u8>, u32>,
    pub(super) special: HashMap<String, u32>,
    tokens: HashMap<u32, Vec<u8>>,
    sentences: Option<Regex>,
    segmentation: Segmentation,
    pub preset: String,
    pub bos_id: Option<u32>,
    pub add_bos: bool,
    pub eos_id: u32,
    pub eot_id: Option<u32>,
    pub eom_id: Option<u32>,
    pub chat_template: Option<String>,
}

fn byte_decoder() -> HashMap<char, u8> {
    let mut next = 256u32;
    (0u8..=255)
        .map(|b| {
            let ch = if matches!(b,33..=126|161..=172|174..=255) {
                char::from(b)
            } else {
                let ch = char::from_u32(next).unwrap();
                next += 1;
                ch
            };
            (ch, b)
        })
        .collect()
}

fn pattern(preset: &str) -> Result<(String, fancy_regex::Regex, Option<Regex>)> {
    let marks = matches!(preset, "qwen35" | "qwen35moe" | "qwen4");
    let preset = match preset {
        _ if marks => "qwen2",
        "minimax-m2" | "inkling2" => "gpt-4o",
        "deepseek-v3" => "joyai-llm",
        "llama3" | "llama-v3" | "llama-bpe" | "qwen2" | "olmo" | "kimi-k2" | "tekken" | "glm4"
        | "gpt-4o" | "joyai-llm" | "bailingmoe2" => preset,
        _ => return Err(format!("unknown tokenizer preset {preset}").into()),
    };
    let letters = if marks { r"\p{L}\p{M}" } else { r"\p{L}" };
    let contr = "(?i:'s|'t|'re|'ve|'m|'ll|'d)";
    let lead = format!(r"[^\r\n\p{{N}}{letters}]?");
    let mut number = if preset == "tekken" {
        r"\p{N}"
    } else {
        r"\p{N}{1,3}"
    };
    let mut word = format!("{contr}|{lead}[{letters}]+");
    let mut punct = format!(r" ?[^\s\p{{N}}{letters}]+[\r\n]*");
    let mut space = r"\s*[\r\n]+|\s+(?!\S)|\s+";
    let mut pre = None;
    if preset == "olmo" {
        word = r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+".into();
        number = r" ?\p{N}+";
        punct = r" ?[^\s\p{N}\p{L}]+".into();
        space = r"\s+(?!\S)|\s+";
    }
    if matches!(preset, "tekken" | "gpt-4o" | "kimi-k2") {
        let upper = r"[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]";
        let lower = r"[\p{Ll}\p{Lm}\p{Lo}\p{M}]";
        let suffix = if preset == "tekken" {
            String::new()
        } else {
            format!("{contr}?")
        };
        word = format!("{lead}{upper}*{lower}+{suffix}|{lead}{upper}+{lower}*{suffix}");
        if preset != "kimi-k2" {
            punct = r" ?[^\s\p{N}\p{L}]+[\r\n/]*".into();
        }
    }
    if preset == "joyai-llm" {
        punct = r" ?[\p{P}\p{S}]+[\r\n]*".into();
        word = r"[[:punct:]][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+".into();
        pre = Some(Regex::new(r"\p{N}{1,3}|[一-龥぀-ゟ゠-ヿ]+")?);
    }
    let re = fancy_regex::Regex::new(&format!("{word}|{number}|{punct}|{space}"))?;
    Ok((preset.into(), re, pre))
}

impl SimpleTokenizer {
    pub fn new(
        normal: impl IntoIterator<Item = (String, u32)>,
        special: impl IntoIterator<Item = (String, u32)>,
        preset: &str,
    ) -> Result<Self> {
        let (preset, words, pre_split) = pattern(preset)?;
        let decoder = byte_decoder();
        let mut tokens = HashMap::new();
        let mut ranks = HashMap::new();
        for (s, id) in normal {
            let bytes = s
                .chars()
                .map(|c| {
                    decoder
                        .get(&c)
                        .copied()
                        .ok_or("unknown byte alphabet symbol")
                })
                .collect::<std::result::Result<Vec<_>, _>>()?;
            tokens.insert(id, bytes.clone());
            ranks.insert(bytes, id);
        }
        Self::assemble(
            ranks,
            tokens,
            special,
            preset,
            Segmentation::BytePair { words, pre_split },
        )
    }

    fn assemble(
        ranks: HashMap<Vec<u8>, u32>,
        mut tokens: HashMap<u32, Vec<u8>>,
        special: impl IntoIterator<Item = (String, u32)>,
        preset: String,
        segmentation: Segmentation,
    ) -> Result<Self> {
        let mut special_tokens = HashMap::new();
        let mut names = Vec::new();
        for (s, id) in special {
            if s.is_empty() {
                return Err("empty special token".into());
            }
            names.push(regex::escape(&s));
            tokens.insert(id, s.as_bytes().to_vec());
            special_tokens.insert(s, id);
        }
        let sentences = if names.is_empty() {
            None
        } else {
            Some(Regex::new(&names.join("|"))?)
        };
        Ok(Self {
            normal: ranks,
            special: special_tokens,
            tokens,
            sentences,
            segmentation,
            preset,
            bos_id: None,
            add_bos: true,
            eos_id: 0,
            eot_id: None,
            eom_id: None,
            chat_template: None,
        })
    }
    pub fn from_gguf_kv(kv: &Metadata) -> Result<Self> {
        let strings = kv
            .get("tokenizer.ggml.tokens")
            .and_then(Value::as_array)
            .ok_or("missing tokenizer vocabulary")?;
        let types = kv
            .get("tokenizer.ggml.token_type")
            .and_then(Value::as_array)
            .ok_or("missing token types")?;
        if strings.len() != types.len() {
            return Err("vocabulary length mismatch".into());
        }
        let (mut special, mut normal): (Vec<(String, u32)>, _) = (Vec::new(), Vec::new());
        for (i, (s, ty)) in strings.iter().zip(types).enumerate() {
            let dst = if matches!(ty.as_u64(), Some(2..=4)) {
                &mut special
            } else {
                &mut normal
            };
            dst.push((
                s.as_str().ok_or("invalid token string")?.into(),
                u32::try_from(i)?,
            ));
        }
        let mut tok = if kv.get("tokenizer.ggml.model").and_then(Value::as_str) == Some("llama") {
            let scores: Vec<f32> = serde_json::from_value(
                kv.get("tokenizer.ggml.scores")
                    .ok_or("missing token scores")?
                    .clone(),
            )?;
            if scores.len() != strings.len() {
                return Err("vocabulary score length mismatch".into());
            }
            let mut tokens = HashMap::new();
            let mut ranks = HashMap::new();
            let mut byte_ids = HashMap::new();
            for (word, id) in normal {
                if types[id as usize] == 6 {
                    let hex = word
                        .strip_prefix("<0x")
                        .and_then(|v| v.strip_suffix('>'))
                        .ok_or("invalid byte token")?;
                    let byte = u8::from_str_radix(hex, 16)?;
                    byte_ids.insert(byte, id);
                    tokens.insert(id, vec![byte]);
                } else {
                    tokens.insert(id, word.replace('▁', " ").into_bytes());
                    ranks.insert(word.into_bytes(), id);
                }
            }
            let add_space = kv
                .get("tokenizer.ggml.add_space_prefix")
                .and_then(Value::as_bool)
                .unwrap_or(true);
            Self::assemble(
                ranks,
                tokens,
                special,
                "llama".into(),
                Segmentation::Llama {
                    scores,
                    byte_ids,
                    add_space,
                },
            )?
        } else {
            let preset = kv
                .get("tokenizer.ggml.pre")
                .and_then(Value::as_str)
                .ok_or("missing pre-tokenizer")?;
            Self::new(normal, special, preset)?
        };
        let id = |key: &str| kv.get(key)?.as_u64()?.try_into().ok();
        tok.bos_id = id("tokenizer.ggml.bos_token_id");
        tok.add_bos = kv
            .get("tokenizer.ggml.add_bos_token")
            .and_then(Value::as_bool)
            .unwrap_or(true);
        tok.eos_id = id("tokenizer.ggml.eos_token_id").unwrap_or_default();
        tok.eot_id =
            id("tokenizer.ggml.eot_token_id").or_else(|| tok.special.get("<|im_end|>").copied());
        tok.eom_id = id("tokenizer.ggml.eom_token_id");
        tok.chat_template = kv
            .get("tokenizer.chat_template")
            .and_then(Value::as_str)
            .map(String::from);
        Ok(tok)
    }
    pub fn from_hf(path: impl AsRef<Path>, preset: &str) -> Result<Self> {
        let dir = path.as_ref();
        let read = |name: &str| -> Result<Value> {
            Ok(serde_json::from_slice(&fs::read(dir.join(name))?)?)
        };
        let (cfg, tok) = (read("config.json")?, read("tokenizer.json")?);
        let config = if dir.join("tokenizer_config.json").exists() {
            read("tokenizer_config.json")?
        } else {
            Value::Null
        };
        let id =
            |v: &Value| -> Result<u32> { Ok(v.as_u64().ok_or("invalid token ID")?.try_into()?) };
        let mut special = vec![];
        for obj in tok["added_tokens"].as_array().into_iter().flatten() {
            special.push((
                obj["content"]
                    .as_str()
                    .ok_or("missing special token")?
                    .to_owned(),
                id(&obj["id"])?,
            ));
        }
        let vocab = tok["model"]["vocab"]
            .as_object()
            .ok_or("missing vocabulary")?;
        let mut normal = Vec::new();
        let added: std::collections::HashSet<_> = special.iter().map(|(k, _)| k).collect();
        for (k, v) in vocab {
            if !added.contains(k) {
                normal.push((k.clone(), id(v)?));
            }
        }
        let mut tokenizer = Self::new(normal, special, preset)?;
        tokenizer.bos_id = config["bos_token"]
            .as_str()
            .and_then(|name| vocab.get(name))
            .map(id)
            .transpose()?;
        let eos = &cfg["eos_token_id"];
        if let Some(ids) = eos.as_array() {
            tokenizer.eos_id = ids.first().map(id).transpose()?.unwrap_or_default();
            tokenizer.eot_id = ids.get(1).map(id).transpose()?;
            tokenizer.eom_id = ids.get(2).map(id).transpose()?;
        } else if !eos.is_null() {
            tokenizer.eos_id = id(eos)?;
        }
        let template = dir.join("chat_template.jinja");
        tokenizer.chat_template = if template.exists() {
            Some(fs::read_to_string(template)?)
        } else {
            config["chat_template"].as_str().map(String::from)
        };
        Ok(tokenizer)
    }
    fn word(&self, bytes: &[u8], out: &mut Vec<u32>) -> Result<()> {
        if let Some(&id) = self.normal.get(bytes) {
            out.push(id);
            return Ok(());
        }
        let mut cuts: Vec<_> = (0..=bytes.len()).collect();
        while let Some((_, i)) = cuts
            .windows(3)
            .enumerate()
            .filter_map(|(i, w)| self.normal.get(&bytes[w[0]..w[2]]).map(|&rank| (rank, i)))
            .min()
        {
            cuts.remove(i + 1);
        }
        for w in cuts.windows(2) {
            out.push(
                *self
                    .normal
                    .get(&bytes[w[0]..w[1]])
                    .ok_or("token not found")?,
            );
        }
        Ok(())
    }
    // Llama SentencePiece BPE starts with Unicode scalars and prioritizes
    // the greatest learned score. A byte token is the final fallback.
    fn llama(
        &self,
        chunk: &str,
        out: &mut Vec<u32>,
        scores: &[f32],
        byte_ids: &HashMap<u8, u32>,
        add_space: bool,
    ) -> Result<()> {
        if chunk.is_empty() {
            return Ok(());
        }
        let mut text = String::new();
        if out.is_empty() && add_space {
            text.push('▁');
        }
        text.push_str(&chunk.replace(' ', "▁"));
        let mut cuts: Vec<_> = text.char_indices().map(|(i, _)| i).collect();
        cuts.push(text.len());
        let data = text.as_bytes();
        loop {
            let mut best = f32::NEG_INFINITY;
            let mut at = None;
            for (i, w) in cuts.windows(3).enumerate() {
                if let Some(&id) = self.normal.get(&data[w[0]..w[2]])
                    && scores[id as usize] > best
                {
                    best = scores[id as usize];
                    at = Some(i + 1);
                }
            }
            let Some(index) = at else {
                break;
            };
            cuts.remove(index);
        }
        for w in cuts.windows(2) {
            let piece = &data[w[0]..w[1]];
            if let Some(&id) = self.normal.get(piece) {
                out.push(id);
            } else {
                for b in piece {
                    out.push(*byte_ids.get(b).ok_or("missing fallback byte")?);
                }
            }
        }
        Ok(())
    }

    fn sentence(&self, chunk: &str, out: &mut Vec<u32>) -> Result<()> {
        let (words, pre_split) = match &self.segmentation {
            Segmentation::BytePair { words, pre_split } => (words, pre_split),
            Segmentation::Llama {
                scores,
                byte_ids,
                add_space,
            } => return self.llama(chunk, out, scores, byte_ids, *add_space),
        };
        let mut pieces = vec![];
        let mut start = 0;
        if let Some(pre) = pre_split {
            for m in pre.find_iter(chunk) {
                pieces.extend([&chunk[start..m.start()], m.as_str()]);
                start = m.end();
            }
        }
        pieces.push(&chunk[start..]);
        for piece in pieces {
            let mut prev = 0;
            for m in words.find_iter(piece) {
                let m = m?;
                if pre_split.is_some() && m.start() != prev {
                    self.word(&piece.as_bytes()[prev..m.start()], out)?;
                }
                self.word(m.as_str().as_bytes(), out)?;
                prev = m.end();
            }
            if pre_split.is_some() && prev != piece.len() {
                self.word(&piece.as_bytes()[prev..], out)?;
            }
        }
        Ok(())
    }
    /// Encode message text as ordinary vocabulary, including literal control-token spellings.
    pub fn encode_ordinary(&self, text: &str) -> Result<Vec<u32>> {
        let mut ids = Vec::new();
        self.sentence(text, &mut ids)?;
        Ok(ids)
    }

    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let mut ids = vec![];
        let mut start = 0;
        if let Some(re) = &self.sentences {
            for token in re.find_iter(text) {
                self.sentence(&text[start..token.start()], &mut ids)?;
                ids.push(self.special[token.as_str()]);
                start = token.end();
            }
        }
        self.sentence(&text[start..], &mut ids)?;
        Ok(ids)
    }
    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        let mut bytes = Vec::new();
        for id in ids {
            bytes.extend_from_slice(self.tokens.get(id).ok_or("unknown token ID")?);
        }
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }
    pub fn is_end(&self, id: u32) -> bool {
        id == self.eos_id || self.eot_id == Some(id) || self.eom_id == Some(id)
    }
    pub fn stream_decoder(&self) -> StreamDecoder<'_> {
        StreamDecoder {
            tokenizer: self,
            bytes: vec![],
        }
    }
}

pub struct StreamDecoder<'a> {
    tokenizer: &'a SimpleTokenizer,
    bytes: Vec<u8>,
}
impl StreamDecoder<'_> {
    pub fn push(&mut self, id: u32) -> Result<String> {
        self.bytes
            .extend_from_slice(self.tokenizer.tokens.get(&id).ok_or("unknown token ID")?);
        let mut out = String::new();
        while !self.bytes.is_empty() {
            match std::str::from_utf8(&self.bytes) {
                Ok(s) => {
                    out.push_str(s);
                    self.bytes.clear();
                }
                Err(e) => {
                    let good = e.valid_up_to();
                    out.push_str(std::str::from_utf8(&self.bytes[..good])?);
                    self.bytes.drain(..good);
                    if let Some(len) = e.error_len() {
                        out.push('�');
                        self.bytes.drain(..len);
                    } else {
                        break;
                    }
                }
            }
        }
        Ok(out)
    }
    pub fn finish(&mut self) -> String {
        String::from_utf8_lossy(&std::mem::take(&mut self.bytes)).into_owned()
    }
}
