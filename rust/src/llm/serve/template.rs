use super::SimpleTokenizer;
use crate::Result;
use minijinja::{Environment, Error, ErrorKind, context, value::Kwargs};
use regex::Regex;
use serde::Serialize;
use serde_json::{Value, ser::Formatter};
use std::fmt::Write;
use std::io;

/// The tokenizer owns the model template and the strings for special IDs.
pub struct ChatTemplate {
    template: Option<Environment<'static>>,
    bos: String,
    eos: String,
    preset: String,
}

fn normalize(messages: &mut [Value]) -> Result<()> {
    for msg in messages {
        msg.get("role")
            .and_then(Value::as_str)
            .ok_or("missing role")?;
        if let Some(calls) = msg.get_mut("tool_calls").and_then(Value::as_array_mut) {
            for call in calls {
                if let Some(args) = call.pointer_mut("/function/arguments")
                    && let Some(s) = args.as_str()
                    && let Ok(json) = serde_json::from_str(s)
                {
                    *args = json;
                }
            }
        }
        match &msg["content"] {
            Value::Null => msg["content"] = Value::String(String::new()),
            Value::String(_) => {}
            Value::Array(parts) => {
                let mut text = String::new();
                for part in parts {
                    if part["type"] != "text" {
                        return Err("only text content is supported".into());
                    }
                    text.push_str(part["text"].as_str().ok_or("missing text")?);
                }
                msg["content"] = Value::String(text);
            }
            _ => return Err("invalid message content".into()),
        }
    }
    Ok(())
}

fn invalid(message: String) -> Error {
    Error::new(ErrorKind::InvalidOperation, message)
}

// Hugging Face's chat-template tojson uses Python json.dumps separators.
struct ChatJson;
impl Formatter for ChatJson {
    fn begin_array_value<W: ?Sized + io::Write>(
        &mut self,
        w: &mut W,
        first: bool,
    ) -> io::Result<()> {
        if !first {
            w.write_all(b", ")?;
        }
        Ok(())
    }
    fn begin_object_key<W: ?Sized + io::Write>(
        &mut self,
        w: &mut W,
        first: bool,
    ) -> io::Result<()> {
        self.begin_array_value(w, first)
    }
    fn begin_object_value<W: ?Sized + io::Write>(&mut self, w: &mut W) -> io::Result<()> {
        w.write_all(b": ")
    }
}

fn tojson(value: minijinja::Value, args: Kwargs) -> std::result::Result<String, Error> {
    let indent: Option<usize> = args.get("indent")?;
    let mut bytes = Vec::new();
    if indent.is_some() {
        // Keep the existing pretty-print behavior for indented templates.
        return serde_json::to_string_pretty(&value).map_err(|e| invalid(e.to_string()));
    }
    value
        .serialize(&mut serde_json::Serializer::with_formatter(
            &mut bytes, ChatJson,
        ))
        .map_err(|e| invalid(e.to_string()))?;
    String::from_utf8(bytes).map_err(|e| invalid(e.to_string()))
}

impl ChatTemplate {
    pub fn new(tok: &SimpleTokenizer, fallback: bool) -> Result<Self> {
        let eos = tok.decode(&[tok.eos_id])?;
        let bos = tok
            .bos_id
            .map(|id| tok.decode(&[id]))
            .transpose()?
            .unwrap_or_default();
        let template = if let Some(src) = tok.chat_template.as_deref().filter(|_| !fallback) {
            let mut env = Environment::new();
            env.set_trim_blocks(true);
            env.set_lstrip_blocks(true);
            env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
            env.set_fuel(Some(5_000_000));
            env.add_global("bos_token", bos.clone());
            env.add_global("eos_token", eos.clone());
            env.add_function(
                "raise_exception",
                |msg: String| -> std::result::Result<(), Error> { Err(invalid(msg)) },
            );
            env.add_function("strftime_now", |fmt: String| {
                let mut s = String::new();
                write!(s, "{}", chrono::Local::now().format(&fmt))
                    .map_err(|e| invalid(e.to_string()))?;
                Ok::<_, Error>(s)
            });
            env.add_filter("tojson", tojson);
            let start = Regex::new(r"(\{%-?\s*)generation\b")?.replace_all(src, "${1}if true");
            let src = Regex::new(r"(\{%-?\s*)endgeneration\b")?.replace_all(&start, "${1}endif");
            env.add_template_owned("chat", src.into_owned())?;
            Some(env)
        } else {
            None
        };
        Ok(Self {
            template,
            bos: if tok.add_bos { bos } else { String::new() },
            eos,
            preset: tok.preset.clone(),
        })
    }
    pub fn render(
        &self,
        messages: &[Value],
        tools: Option<&Value>,
        add_generation_prompt: bool,
        preserve_thinking: bool,
    ) -> Result<String> {
        let mut messages = messages.to_vec();
        normalize(&mut messages)?;
        if let Some(env) = &self.template {
            return Ok(env
                .get_template("chat")?
                .render(context! {messages,tools,add_generation_prompt,preserve_thinking})?);
        }
        let mut out = self.bos.clone();
        let preset = self.preset.as_str();
        if preset == "glm4" {
            out.push_str("<sop>");
        }
        let end = match preset {
            "olmo" => "\n".into(),
            "qwen2" => format!("{}\n", self.eos),
            "glm4" => String::new(),
            "tekken" => "[/INST]".into(),
            _ => self.eos.clone(),
        };
        let role = |name: &str| -> Result<String> {
            Ok(match preset {
                "olmo" => format!("<|{name}|>\n"),
                "kimi-k2" => format!("<|im_{name}|>{name}<|im_middle|>"),
                "qwen2" => format!("<|im_start|>{name}\n"),
                "glm4" => format!("<|{name}|>"),
                "tekken" => match name {
                    "user" => "[INST]".into(),
                    "assistant" => String::new(),
                    _ => return Err("unsupported Tekken message role".into()),
                },
                _ => format!("<|start_header_id|>{name}<|end_header_id|>\n\n"),
            })
        };
        for msg in &messages {
            out.push_str(&role(msg["role"].as_str().unwrap())?);
            out.push_str(msg["content"].as_str().unwrap());
            out.push_str(&end);
        }
        if add_generation_prompt {
            out.push_str(&role("assistant")?);
        }
        Ok(out)
    }
}
