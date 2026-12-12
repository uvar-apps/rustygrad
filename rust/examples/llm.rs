//! Generate text from a local dense GGUF checkpoint.
use rustygrad::{
    Device, Generator, Result,
    llm::{model::Transformer, tokenizer::SimpleTokenizer},
};
use std::io::{self, Write};

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let file = args
        .next()
        .ok_or("usage: llm model.gguf [prompt] [max_new_tokens] [temperature]")?;
    let prompt = args.next().unwrap_or_else(|| "Once upon a time".into());
    let count = args.next().map(|x| x.parse()).transpose()?.unwrap_or(32);
    let temp = args.next().map(|x| x.parse()).transpose()?.unwrap_or(0.);
    let (mut model, metadata) = Transformer::from_gguf(file, Device::from_env()?, Some(4096))?;
    let tokenizer = SimpleTokenizer::from_gguf_kv(&metadata)?;
    let mut ids = tokenizer.encode(&prompt)?;
    if tokenizer.add_bos
        && let Some(id) = tokenizer.bos_id
    {
        ids.insert(0, id);
    }
    let mut decode = tokenizer.stream_decoder();
    print!("{prompt}");
    model.generate(&ids, 32, count, temp, &mut Generator::new(42), |id| {
        if tokenizer.is_end(id) {
            return Ok(false);
        }
        print!("{}", decode.push(id)?);
        io::stdout().flush()?;
        Ok(true)
    })?;
    println!("{}", decode.finish());
    Ok(())
}
