use regex::Regex;
use serde_json::{Map, Value, json};
use std::sync::LazyLock;

struct Format {
    marker: &'static str,
    think: &'static str,
    end_think: &'static str,
    start: &'static str,
    end: &'static str,
    call: &'static str,
}
const FORMATS: [Format; 4] = [
    Format {
        marker: "<tool_call>",
        think: "<think>",
        end_think: "</think>",
        start: "",
        end: "<tool_call>",
        call: r"(?s)<tool_call>\s*(.*?)\s*(?:</tool_call>|$)",
    },
    Format {
        marker: "<|close|>",
        think: "<|open|>think<|sep|>",
        end_think: "<|close|>think<|sep|><|open|>response<|sep|>",
        start: "",
        end: "<|close|>response<|sep|>",
        call: r"(?s)<\|open\|>call \s*(.*?)\s*(?:<\|close\|>call<\|sep\|>|$)",
    },
    Format {
        marker: "｜DSML｜",
        think: "<think>",
        end_think: "</think>",
        start: "",
        end: "\n\n<｜DSML｜",
        call: r"(?s)<｜DSML｜ ?invoke (.*?)\s*(?:</｜DSML｜ ?invoke>|$)",
    },
    Format {
        marker: "<|content_invoke_tool_json|>",
        think: "<|message_model|><|content_thinking|>",
        end_think: "<|end_message|>",
        start: "<|message_model|><|content_text|>",
        end: "<|end_message|>",
        call: r"(?s)<\|content_invoke_tool_json\|>(.*?)(?:<\|end_message\|>|$)",
    },
];

/// Parse model output into a function name and arguments. No function is executed.
pub fn parse_tool_call(text: &str) -> Option<(String, Value)> {
    let text = text.trim();
    if text.starts_with('{') {
        let call: Value = serde_json::from_str(text).ok()?;
        let args = ["arguments", "parameters", "args"]
            .iter()
            .find_map(|k| call.get(*k))
            .cloned()
            .unwrap_or(json!({}));
        return Some((call["name"].as_str()?.into(), args));
    }
    static PATTERNS: LazyLock<[(Regex, Regex); 4]> = LazyLock::new(|| {
        [
        (r#"(?s)^tool="([^"]+)"(?: index="\d+")?<\|sep\|>(.*)$"#,r#"(?s)<\|open\|>argument key="([^"]+)" type="([^"]+)"<\|sep\|>(.*?)<\|close\|>argument<\|sep\|>"#),
        (r#"(?s)^name="([^"]+)">(.*)$"#,r#"(?s)<｜DSML｜ ?parameter name="([^"]+)" string="(true|false)">(.*?)</｜DSML｜ ?parameter>"#),
        (r"(?s)^<function=([^>]+)>\s*(.*?)\s*(?:</function>)?$",r"(?s)<parameter=([^>]+)>(.*?)</parameter>"),
        (r"(?s)^([\w.-]+)\s*((?:<arg_key>[^<]+</arg_key>\s*<arg_value>.*?</arg_value>\s*)*)$",r"(?s)<arg_key>([^<]+)</arg_key>\s*<arg_value>(.*?)</arg_value>"),
    ].map(|(f,a)|(Regex::new(f).unwrap(),Regex::new(a).unwrap()))
    });
    for (i, (function, argument)) in PATTERNS.iter().enumerate() {
        let Some(cap) = function.captures(text) else {
            continue;
        };
        let decode = |s: &str| {
            if i == 0 {
                s.replace("&quot;", "\"").replace("&amp;", "&")
            } else {
                s.to_owned()
            }
        };
        if i < 2 && !argument.replace_all(&cap[2], "").trim().is_empty() {
            return None;
        }
        let mut args = Map::new();
        for arg in argument.captures_iter(&cap[2]) {
            let val = if i < 2 {
                if arg[2] == *["string", "true"][i] {
                    Value::String(arg[3].into())
                } else {
                    serde_json::from_str(&arg[3]).ok()?
                }
            } else {
                let raw = arg[2]
                    .strip_prefix("\r\n")
                    .or_else(|| arg[2].strip_prefix('\n'))
                    .unwrap_or(&arg[2]);
                let raw = raw
                    .strip_suffix("\r\n")
                    .or_else(|| raw.strip_suffix('\n'))
                    .unwrap_or(raw);
                serde_json::from_str(raw).unwrap_or_else(|_| Value::String(raw.into()))
            };
            args.insert(decode(&arg[1]), val);
        }
        return Some((decode(&cap[1]), Value::Object(args)));
    }
    None
}

enum Mode {
    Start,
    Think,
    Text,
    Calls,
}
pub(super) struct Router {
    fmt: &'static Format,
    buf: String,
    mode: Mode,
}

impl Router {
    pub fn new(has: impl Fn(&str) -> bool, prompt: &str) -> Self {
        let fmt = FORMATS
            .iter()
            .find(|f| has(f.marker))
            .unwrap_or(&FORMATS[0]);
        let reasoning = FORMATS.iter().any(|f| prompt.trim_end().ends_with(f.think));
        Self {
            fmt,
            buf: String::new(),
            mode: if reasoning { Mode::Think } else { Mode::Start },
        }
    }

    pub fn push(&mut self, piece: &str, done: bool) -> Vec<Value> {
        self.buf.push_str(piece);
        let mut out = Vec::new();
        let f = self.fmt;
        loop {
            let (field, tag, next) = match self.mode {
                Mode::Start => {
                    if !done
                        && [f.think, f.start]
                            .iter()
                            .any(|t| t.len() > self.buf.len() && t.starts_with(&self.buf))
                    {
                        break;
                    }
                    if self.buf.starts_with(f.think) {
                        self.buf.drain(..f.think.len());
                        self.mode = Mode::Think;
                    } else if self.buf.starts_with(f.start) {
                        self.buf.drain(..f.start.len());
                        self.mode = Mode::Text;
                    } else {
                        self.mode = Mode::Calls;
                    }
                    continue;
                }
                Mode::Think => (
                    "reasoning_content",
                    f.end_think,
                    if f.start.is_empty() {
                        Mode::Text
                    } else {
                        Mode::Start
                    },
                ),
                Mode::Text => (
                    "content",
                    f.end,
                    if f.start.is_empty() {
                        Mode::Calls
                    } else {
                        Mode::Start
                    },
                ),
                Mode::Calls => break,
            };
            let found = self.buf.find(tag);
            let n = found.unwrap_or_else(|| {
                // Keep a partial delimiter in the buffer until the next token.
                let hold = if done {
                    0
                } else {
                    tag.char_indices()
                        .rev()
                        .map(|(i, _)| i)
                        .find(|&i| self.buf.ends_with(&tag[..i]))
                        .unwrap_or(0)
                };
                self.buf.len() - hold
            });
            if n != 0 {
                out.push(json!({(field):&self.buf[..n]}));
                self.buf.drain(..n);
            }
            if found.is_none() {
                break;
            }
            if !matches!(next, Mode::Calls) {
                self.buf.drain(..tag.len());
            }
            self.mode = next;
        }
        out
    }

    pub fn finish(&mut self, tail: &str, id: &str) -> Vec<Value> {
        let mut out = self.push(tail, true);
        let mut calls = vec![];
        if !self.buf.is_empty() {
            let re = Regex::new(self.fmt.call).unwrap();
            for call in re.captures_iter(&self.buf) {
                if let Some((name, args)) = parse_tool_call(&call[1]) {
                    let idx = calls.len();
                    let args = args
                        .as_str()
                        .map(String::from)
                        .unwrap_or_else(|| args.to_string());
                    calls.push(
                        json!({"type":"function","index":idx,"id":format!("call_{id}_{idx}"),
                      "function":{"name":name,"arguments":args}}),
                    );
                } else {
                    out.push(json!({"content":&call[0]}));
                }
            }
        }
        if !calls.is_empty() {
            out.push(json!({"tool_calls":calls}));
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn streamed_delimiters_and_calls() {
        let input = "<think>a</think>Hello 🦀<tool_call>{\"name\":\"add\",\"arguments\":{\"a\":3}}</tool_call>";
        for (split, _) in input.char_indices() {
            let mut router = Router::new(|_| false, "");
            let mut parts = router.push(&input[..split], false);
            parts.extend(router.finish(&input[split..], "id"));
            let join = |key: &str| {
                parts
                    .iter()
                    .filter_map(|part| part[key].as_str())
                    .collect::<String>()
            };
            assert_eq!(join("content"), "Hello 🦀");
            assert_eq!(join("reasoning_content"), "a");
            assert_eq!(
                parts.last().unwrap()["tool_calls"][0]["function"],
                json!({"name":"add","arguments":"{\"a\":3}"})
            );
        }
        let mut router = Router::new(|_| false, "<think>\n");
        let parts = router.finish("a</think>x<tool_call>{wrong}</tool_call>", "id");
        assert_eq!(
            parts,
            vec![
                json!({"reasoning_content":"a"}),
                json!({"content":"x"}),
                json!({"content":"<tool_call>{wrong}</tool_call>"})
            ]
        );
    }

    #[test]
    fn tool_formats() {
        for text in [
            r#"{"name":"get","parameters":{"a":1}}"#,
            r#"<function=get><parameter=a>1</parameter></function>"#,
            r#"get<arg_key>a</arg_key><arg_value>1</arg_value>"#,
            r#"name="get"><｜DSML｜ parameter name="a" string="false">1</｜DSML｜ parameter>"#,
            r#"tool="get" index="1"<|sep|><|open|>argument key="a" type="integer"<|sep|>1<|close|>argument<|sep|>"#,
        ] {
            assert_eq!(
                parse_tool_call(text),
                Some(("get".into(), json!({"a":1}))),
                "{text}"
            );
        }
        assert!(parse_tool_call(r#"tool="get"<|sep|>broken"#).is_none());
    }
}
