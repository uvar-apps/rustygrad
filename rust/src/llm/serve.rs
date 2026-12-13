//! A local chat completions API. HTTP runs on a separate thread so GPU execution
//! and the cache stay with the thread that owns the transformer.
use super::{model::Transformer, tokenizer::SimpleTokenizer};
use crate::{Generator, Result};
use axum::{
    Json, Router,
    extract::State,
    http::StatusCode,
    response::{Html, IntoResponse, Response, Sse, sse::Event},
    routing::{get, post},
};
use serde_json::{Value, json};
use std::{
    convert::Infallible,
    net::TcpListener,
    sync::{
        atomic::{AtomicU64, Ordering},
        mpsc,
    },
    thread,
};
use tokio::sync::{mpsc as stream, oneshot};
use tokio_stream::wrappers::ReceiverStream;

mod router;
mod template;
pub use router::parse_tool_call;
pub use template::ChatTemplate;

pub struct Server {
    model: Transformer,
    tokenizer: SimpleTokenizer,
    template: ChatTemplate,
    name: String,
    rng: Generator,
}
struct Job {
    body: Value,
    reply: oneshot::Sender<Response>,
}

fn error(status: StatusCode, code: &str, message: &str) -> Response {
    let kind = if status.is_client_error() {
        "invalid_request_error"
    } else {
        "server_error"
    };
    (
        status,
        Json(json!({"error":{"message":message,"type":kind,"code":code}})),
    )
        .into_response()
}

async fn request(State(tx): State<mpsc::SyncSender<Job>>, Json(body): Json<Value>) -> Response {
    let (reply, rx) = oneshot::channel();
    if tx.try_send(Job { body, reply }).is_err() {
        return error(
            StatusCode::SERVICE_UNAVAILABLE,
            "busy",
            "generation queue is full",
        );
    }
    rx.await.unwrap_or_else(|_| {
        error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "generation_failed",
            "model worker unavailable",
        )
    })
}

struct Prompt {
    text: String,
    ids: Vec<u32>,
    limit: usize,
    temperature: f32,
}

impl Server {
    pub fn new(model: Transformer, tokenizer: SimpleTokenizer, name: &str) -> Result<Self> {
        let template = ChatTemplate::new(&tokenizer, false)?;
        Ok(Self {
            model,
            tokenizer,
            template,
            name: name.to_owned(),
            rng: Generator::new(42),
        })
    }

    pub fn serve(self, listener: TcpListener) -> Result<()> {
        self.serve_until(listener, std::future::pending())
    }

    pub fn serve_until(
        mut self,
        listener: TcpListener,
        shutdown: impl Future<Output = ()> + Send + 'static,
    ) -> Result<()> {
        listener.set_nonblocking(true)?;
        let (tx, rx) = mpsc::sync_channel(32);
        let list = json!({"object":"list","data":[{"id":self.name,"object":"model"}]});
        const HTML: &str = include_str!("../../../tinygrad/llm/chat.html");
        const MD: &str = include_str!(
            "../../../tinygrad/viz/assets/cdn.jsdelivr.net/npm/markdown-it@15.0.1/dist/browser/markdown-it.umd.min.js"
        );
        let routes=Router::new()
            .route("/",get(||async{Html(HTML)}))
            .route("/assets/cdn.jsdelivr.net/npm/markdown-it@15.0.1/dist/browser/markdown-it.umd.min.js",
                get(||async{([("content-type","application/javascript")],MD)}))
            .route("/v1/models",get(move ||async move{Json(list)}))
            .route("/v1/chat/completions",post(request)).with_state(tx);
        thread::scope(|scope| {
            let http = scope.spawn(move || -> Result<()> {
                let runtime = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()?;
                runtime.block_on(async move {
                    let listener = tokio::net::TcpListener::from_std(listener)?;
                    axum::serve(listener, routes)
                        .with_graceful_shutdown(shutdown)
                        .await?;
                    Ok(())
                })
            });
            for job in rx {
                if !job.reply.is_closed() {
                    self.handle(job);
                }
            }
            http.join().map_err(|_| "HTTP thread panicked")?
        })
    }

    fn prepare(&self, body: &Value) -> Result<Prompt> {
        let messages = body["messages"]
            .as_array()
            .filter(|m| !m.is_empty())
            .ok_or("expected nonempty messages")?;
        let text = self
            .template
            .render(messages, body.get("tools"), true, true)?;
        let ids = self.tokenizer.encode(&text)?;
        if ids.is_empty() {
            return Err("empty prompt".into());
        }
        let limit = match body
            .get("max_completion_tokens")
            .or_else(|| body.get("max_tokens"))
        {
            None | Some(Value::Null) => self.model.config().max_context,
            Some(v) => usize::try_from(
                v.as_u64()
                    .filter(|&n| n > 0)
                    .ok_or("expected a positive token limit")?,
            )?,
        };
        let temperature = match body.get("temperature") {
            Some(v) => v.as_f64().ok_or("invalid temperature")? as f32,
            None => 0.,
        };
        if !temperature.is_finite() || temperature < 0. {
            return Err("invalid temperature".into());
        }
        Ok(Prompt {
            text,
            ids,
            limit,
            temperature,
        })
    }

    fn handle(&mut self, Job { body, reply }: Job) {
        let prompt = match self.prepare(&body) {
            Ok(p) => p,
            Err(e) => {
                let _ = reply.send(error(
                    StatusCode::BAD_REQUEST,
                    "invalid_request",
                    &e.to_string(),
                ));
                return;
            }
        };
        if prompt.ids.len() >= self.model.config().max_context {
            let _ = reply.send(error(
                StatusCode::BAD_REQUEST,
                "context_length_exceeded",
                "prompt exceeds model context",
            ));
            return;
        }
        let name = body["model"].as_str().unwrap_or(&self.name);
        let streaming = body["stream"] == true;
        let include_usage = !streaming || body["stream_options"]["include_usage"] == true;
        let continuous = include_usage && body["stream_options"]["continuous_usage_stats"] == true;
        let now = chrono::Utc::now();
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let id = format!(
            "{:x}{:08x}",
            now.timestamp_micros(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        );
        let base = json!({"id":format!("chatcmpl-{id}"),"object":"chat.completion.chunk","created":now.timestamp(),"model":name});
        let cached = self.model.get_start_pos(&prompt.ids);
        let mut output = Completion::new(base, prompt.ids.len(), cached, continuous);
        let reply = if streaming {
            let (tx, rx) = stream::channel(16);
            let sse = Sse::new(ReceiverStream::new(rx));
            if reply.send(sse.into_response()).is_err() {
                return;
            }
            output.stream = Some(tx);
            None
        } else {
            Some(reply)
        };
        let mut decoder = self.tokenizer.stream_decoder();
        let mut router =
            router::Router::new(|tag| self.tokenizer.special.contains_key(tag), &prompt.text);
        let mut reason = "length";
        if output
            .delta(json!({"role":"assistant","content":""}), None)
            .is_err()
        {
            return;
        }
        let result = self.model.generate(
            &prompt.ids,
            32,
            prompt.limit,
            prompt.temperature,
            &mut self.rng,
            |id| {
                if reply.as_ref().is_some_and(oneshot::Sender::is_closed) {
                    return Ok(false);
                }
                if self.tokenizer.is_end(id) {
                    reason = "stop";
                    return Ok(false);
                }
                output.tokens += 1;
                for delta in router.push(&decoder.push(id)?, false) {
                    output.delta(delta, None)?;
                }
                Ok(true)
            },
        );
        if let Err(e) = result {
            if let Some(reply) = reply {
                let _ = reply.send(error(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "generation_failed",
                    &e.to_string(),
                ));
            } else {
                let _=output.event(&json!({"error":{"message":e.to_string(),"type":"server_error","code":"generation_failed"}}).to_string());
                let _ = output.event("[DONE]");
            }
            return;
        }
        for delta in router.finish(&decoder.finish(), &id) {
            if delta.get("tool_calls").is_some() && reason == "stop" {
                reason = "tool_calls";
            }
            if output.delta(delta, None).is_err() {
                return;
            }
        }
        if let Some(reply) = reply {
            let _ = reply.send(Json(output.response(reason)).into_response());
        } else if output.delta(json!({}), Some(reason)).is_ok() {
            if include_usage {
                let mut chunk = output.base.clone();
                chunk["choices"] = json!([]);
                chunk["usage"] = output.usage();
                let _ = output.event(&chunk.to_string());
            }
            let _ = output.event("[DONE]");
        }
    }
}

struct Completion {
    base: Value,
    tokens: usize,
    prompt: usize,
    cached: usize,
    continuous: bool,
    stream: Option<stream::Sender<std::result::Result<Event, Infallible>>>,
    content: String,
    reasoning: String,
    calls: Vec<Value>,
}
impl Completion {
    fn new(base: Value, prompt: usize, cached: usize, continuous: bool) -> Self {
        Self {
            base,
            tokens: 0,
            prompt,
            cached,
            continuous,
            stream: None,
            content: String::new(),
            reasoning: String::new(),
            calls: vec![],
        }
    }
    fn usage(&self) -> Value {
        json!({"prompt_tokens":self.prompt,"completion_tokens":self.tokens,"total_tokens":self.prompt+self.tokens,
            "prompt_tokens_details":{"cached_tokens":self.cached}})
    }
    fn event(&self, data: &str) -> Result<()> {
        if let Some(tx) = &self.stream {
            tx.blocking_send(Ok(Event::default().data(data)))
                .map_err(|_| "client disconnected")?;
        }
        Ok(())
    }
    fn delta(&mut self, mut delta: Value, reason: Option<&str>) -> Result<()> {
        if self.stream.is_some() {
            let mut chunk = self.base.clone();
            chunk["choices"] = json!([{"index":0,"delta":delta,"finish_reason":reason}]);
            if self.continuous {
                chunk["usage"] = self.usage();
            }
            self.event(&chunk.to_string())
        } else {
            self.content
                .push_str(delta["content"].as_str().unwrap_or_default());
            self.reasoning
                .push_str(delta["reasoning_content"].as_str().unwrap_or_default());
            if let Some(calls) = delta["tool_calls"].as_array_mut() {
                for call in calls.drain(..) {
                    if let Value::Object(mut c) = call {
                        c.remove("index");
                        self.calls.push(c.into());
                    }
                }
            }
            Ok(())
        }
    }

    fn response(mut self, reason: &str) -> Value {
        self.base["usage"] = self.usage();
        let mut msg = json!({"role":"assistant","content":(!self.content.is_empty()).then_some(&self.content)});
        if !self.reasoning.is_empty() {
            msg["reasoning_content"] = self.reasoning.into();
        }
        if !self.calls.is_empty() {
            msg["tool_calls"] = self.calls.into();
        }
        self.base["object"] = "chat.completion".into();
        self.base["choices"] = json!([{"index":0,"message":msg,"finish_reason":reason}]);
        self.base
    }
}
