//! Train a two-layer classifier without external data.
use rustygrad::{
    Device, Generator, Result, Tensor,
    nn::{Adam, Linear},
};

fn main() -> Result<()> {
    let device = Device::from_env()?;
    let mut rng = Generator::new(42);
    let x = Tensor::from([[0., 0.], [0., 1.], [1., 0.], [1., 1.]]).to(device);
    let mut hidden = Linear::new(2, 8, true, device, &mut rng);
    let mut output = Linear::new(8, 2, true, device, &mut rng);
    let mut opt = Adam::new(0.05);
    for step in 0..=100 {
        let logits = output.forward(&hidden.forward(&x).tanh());
        let loss = logits.sparse_categorical_crossentropy(&[0, 1, 1, 0]);
        if step % 20 == 0 {
            println!("{device:?} step {step:3}  loss {:.6}", loss.item()?);
        }
        if step == 100 {
            let probabilities = logits.softmax(-1).to_vec()?;
            println!(
                "P(XOR = 1) {:?}",
                probabilities.iter().skip(1).step_by(2).collect::<Vec<_>>()
            );
            assert!(loss.item()? < 0.02);
            break;
        }
        opt.step(
            hidden.parameters().chain(output.parameters()),
            &loss.backward(),
        )?;
    }
    Ok(())
}
