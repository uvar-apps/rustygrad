#![cfg(feature = "serve")]
use rustygrad::{
    Result, Tensor,
    llm::{
        model::{Transformer, TransformerConfig},
        serve::{ChatTemplate, Server},
        tokenizer::SimpleTokenizer,
    },
    nn::state::StateDict,
};
use serde_json::{Value, json};
use std::net::TcpListener;

fn tokenizer() -> Result<SimpleTokenizer> {
    let mut tok = SimpleTokenizer::new(
        [("a".to_owned(), 0), ("b".to_owned(), 1)],
        [("<end>".to_owned(), 2)],
        "qwen2",
    )?;
    tok.eos_id = 2;
    Ok(tok)
}

#[test]
fn templates_and_messages() -> Result<()> {
    let mut tok = tokenizer()?;
    let messages =
        [json!({"role":"user","content":[{"type":"text","text":"a"},{"type":"text","text":"b"}]})];
    let expected = "<|im_start|>user\nab<end>\n<|im_start|>assistant\n";
    assert_eq!(
        ChatTemplate::new(&tok, true)?.render(&messages, None, true, false)?,
        expected
    );
    tok.chat_template = Some(
        "{% generation %}{{ messages[0].content.strip() }}{{ eos_token }}{% endgeneration %}"
            .into(),
    );
    assert_eq!(
        ChatTemplate::new(&tok, false)?.render(&messages, None, true, false)?,
        "ab<end>"
    );
    tok.chat_template =
        Some("{{ messages[0].tool_calls[0].function.arguments.a }} {{ tools | tojson }}".into());
    let messages = [
        json!({"role":"assistant","content":null,"tool_calls":[{"function":{"arguments":"{\"a\":7}"}}]}),
    ];
    assert_eq!(
        ChatTemplate::new(&tok, false)?.render(&messages, Some(&json!(["<>&"])), true, false)?,
        "7 [\"<>&\"]"
    );
    tok.chat_template = Some("{{ tools | tojson }}".into());
    let tools: Value = serde_json::from_str(
        r#"[{"type":"function","function":{"name":"f","args":["é","x, y"]}}]"#,
    )?;
    assert_eq!(
        ChatTemplate::new(&tok, false)?.render(&messages, Some(&tools), true, false)?,
        r#"[{"type": "function", "function": {"name": "f", "args": ["é", "x, y"]}}]"#
    );
    tok.chat_template = Some("{{ raise_exception('wrong role') }}".into());
    assert!(
        ChatTemplate::new(&tok, false)?
            .render(&messages, None, true, false)
            .is_err()
    );
    Ok(())
}

fn model() -> Result<Transformer> {
    let mut sd = StateDict::new();
    sd.insert(
        "token_embd.weight".into(),
        Tensor::from([[1., 0.], [0., 1.], [0., 0.]]),
    );
    for key in ["output_norm", "blk.0.attn_norm", "blk.0.ffn_norm"] {
        sd.insert(format!("{key}.weight"), Tensor::ones([2]));
    }
    for key in [
        "attn_q",
        "attn_k",
        "attn_v",
        "attn_output",
        "ffn_gate",
        "ffn_up",
        "ffn_down",
    ] {
        sd.insert(format!("blk.0.{key}.weight"), Tensor::zeros([2, 2]));
    }
    Transformer::from_state_dict(
        TransformerConfig {
            num_blocks: 1,
            dim: 2,
            hidden_dim: 2,
            experts: None,
            n_heads: 1,
            n_kv_heads: 1,
            head_dim: 2,
            norm_eps: 1e-5,
            vocab_size: 3,
            max_context: 8,
            rope_theta: 10000.,
            rope_dim: 2,
            rope_interleave: false,
            yarn: None,
            sliding_window: 0,
            logit_softcap: 0.,
        },
        sd,
    )
}

#[test]
fn chat_api() -> Result<()> {
    let mut tok = tokenizer()?;
    tok.chat_template = Some("{{messages[0].content}}".into());
    let server = Server::new(model()?, tok, "example")?;
    let listener = TcpListener::bind(("127.0.0.1", 0))?;
    let url = format!("http://{}", listener.local_addr()?);
    let (shutdown, rx) = tokio::sync::oneshot::channel();
    let client = std::thread::spawn(move || -> Result<()> {
        let html = ureq::get(format!("{url}/"))
            .call()?
            .body_mut()
            .read_to_string()?;
        let script = html
            .split_once(r#"<script src="./"#)
            .and_then(|(_, src)| src.split_once('"'))
            .ok_or("missing chat script")?
            .0;
        let js = ureq::get(format!("{url}/{script}"))
            .call()?
            .body_mut()
            .read_to_string()?;
        assert!(js.contains("markdownit"));
        let models = ureq::get(format!("{url}/v1/models"))
            .call()?
            .body_mut()
            .read_to_string()?;
        assert_eq!(
            serde_json::from_str::<Value>(&models)?["data"][0]["id"],
            "example"
        );
        let send = |data: Value| {
            ureq::post(format!("{url}/v1/chat/completions"))
                .header("content-type", "application/json")
                .send(data.to_string())
        };
        let mut body =
            json!({"model":"example","messages":[{"role":"user","content":"ab"}],"max_tokens":3});
        let plain = send(body.clone())?.body_mut().read_to_string()?;
        let reply: Value = serde_json::from_str(&plain)?;
        assert_eq!(reply["choices"][0]["message"]["content"], "bbb");
        assert_eq!(reply["choices"][0]["finish_reason"], "length");
        assert_eq!(reply["usage"]["total_tokens"], 5);
        body["stream"] = true.into();
        body["stream_options"] = json!({"include_usage":true});
        let data = send(body.clone())?.body_mut().read_to_string()?;
        let mut lines: Vec<_> = data
            .lines()
            .filter_map(|l| l.strip_prefix("data: "))
            .collect();
        assert_eq!(lines.pop(), Some("[DONE]"));
        let chunks = lines
            .into_iter()
            .map(serde_json::from_str)
            .collect::<serde_json::Result<Vec<Value>>>()?;
        assert_eq!(
            chunks.last().unwrap()["usage"]["prompt_tokens_details"]["cached_tokens"],
            1
        );
        assert_eq!(
            chunks
                .iter()
                .filter_map(|c| c["choices"][0]["delta"]["content"].as_str())
                .collect::<String>(),
            "bbb"
        );
        body["messages"][0]["content"] = "bbbbbbbb".into();
        assert!(matches!(send(body), Err(ureq::Error::StatusCode(400))));
        let _ = shutdown.send(());
        Ok(())
    });
    server.serve_until(listener, async move {
        let _ = rx.await;
    })?;
    client.join().unwrap()
}
