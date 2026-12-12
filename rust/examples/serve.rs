//! Serve a local GGUF checkpoint with a browser UI and a chat completions API.
use rustygrad::{
    Device, Result,
    llm::{model::Transformer, serve::Server, tokenizer::SimpleTokenizer},
};
fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let path = args
        .next()
        .ok_or("usage: serve model.gguf [port] [max_context]")?;
    let port = args.next().map(|s| s.parse()).transpose()?.unwrap_or(8000);
    let max_context = args.next().map(|s| s.parse()).transpose()?.unwrap_or(4096);
    let (model, metadata) = Transformer::from_gguf(&path, Device::from_env()?, Some(max_context))?;
    let name = metadata
        .get("general.name")
        .and_then(|s| s.as_str())
        .unwrap_or("rustygrad");
    let tok = SimpleTokenizer::from_gguf_kv(&metadata)?;
    let listener = std::net::TcpListener::bind(("127.0.0.1", port))?;
    let server = Server::new(model, tok, name)?;
    eprintln!("Serving {name} on http://{}", listener.local_addr()?);
    server.serve(listener)
}
