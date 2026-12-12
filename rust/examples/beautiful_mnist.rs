//! Port of examples/beautiful_mnist.py. See rust/README.md for the IDX files.
use rustygrad::{
    Device, Generator, Result, Tensor, TinyJit,
    nn::{Adam, BatchNorm, Conv2d, Linear, datasets::Mnist},
};

struct Model {
    conv1: Conv2d,
    conv2: Conv2d,
    norm1: BatchNorm,
    conv3: Conv2d,
    conv4: Conv2d,
    norm2: BatchNorm,
    head: Linear,
}

impl Model {
    fn new(device: Device, rng: &mut Generator) -> Self {
        let mut conv =
            |cin, cout, k| Conv2d::new(cin, cout, [k, k], Default::default(), true, device, rng);
        Self {
            conv1: conv(1, 32, 5),
            conv2: conv(32, 32, 5),
            norm1: BatchNorm::new(32, device),
            conv3: conv(32, 64, 3),
            conv4: conv(64, 64, 3),
            norm2: BatchNorm::new(64, device),
            head: Linear::new(576, 10, true, device, rng),
        }
    }

    fn forward(&mut self, x: &Tensor, training: bool) -> Result<Tensor> {
        let x = self.conv1.forward(x).relu();
        let x = self.conv2.forward(&x).relu();
        let x = self.norm1.forward(&x, training)?.max_pool2d([2, 2], [2, 2]);
        let x = self.conv3.forward(&x).relu();
        let x = self.conv4.forward(&x).relu();
        let x = self.norm2.forward(&x, training)?.max_pool2d([2, 2], [2, 2]);
        Ok(self.head.forward(&x.flatten(1)))
    }

    fn parameters(&mut self) -> impl Iterator<Item = &mut Tensor> {
        self.conv1
            .parameters()
            .chain(self.conv2.parameters())
            .chain(self.norm1.parameters())
            .chain(self.conv3.parameters())
            .chain(self.conv4.parameters())
            .chain(self.norm2.parameters())
            .chain(self.head.parameters())
    }
}

fn setting(name: &str, default: usize) -> Result<usize> {
    let n = std::env::var(name).map_or(Ok(default), |s| s.parse())?;
    if n == 0 {
        return Err(format!("{name} must be positive").into());
    }
    Ok(n)
}

fn main() -> Result<()> {
    let device = Device::from_env()?;
    let path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "target/mnist".into());
    let train = Mnist::load(&path, true)?;
    let test = Mnist::load(&path, false)?;
    let steps = setting("STEPS", 70)?;
    let batch = setting("BS", 512)?;
    let eval = setting("EVAL", test.samples())?.min(test.samples());
    let mut rng = Generator::new(42);
    let mut model = Model::new(device, &mut rng);
    let mut opt = Adam::new(0.001);
    for i in 1..=steps {
        let indices: Vec<_> = rng
            .rand([batch])
            .to_vec()?
            .iter()
            .map(|&u| (u * train.samples() as f32) as usize)
            .collect();
        let (x, y) = train.batch(&indices, device);
        let loss = model.forward(&x, true)?.sparse_categorical_crossentropy(&y);
        if i == 1 || i % 10 == 0 || i == steps {
            println!("{device:?} step {i}/{steps}  loss {:.5}", loss.item()?);
        }
        opt.step(model.parameters(), &loss.backward())?;
    }
    let example = Tensor::zeros([batch.min(eval), 1, 28, 28]).to(device);
    let predict = TinyJit::capture([&example], |[x]| Ok([model.forward(&x, false)?]))?;
    let mut correct = 0;
    for indices in (0..eval).collect::<Vec<_>>().chunks(batch) {
        let (x, y) = test.batch(indices, device);
        let logits = if x.shape() == example.shape() {
            let [out] = predict.run([&x])?;
            out
        } else {
            model.forward(&x, false)?
        };
        let scores = logits.to_vec()?;
        for (row, label) in scores.as_chunks::<10>().0.iter().zip(y) {
            let pred = (0..10).max_by(|&i, &j| row[i].total_cmp(&row[j])).unwrap();
            correct += usize::from(pred == label);
        }
    }
    println!(
        "MNIST test accuracy {:.2}% ({correct}/{eval})",
        correct as f64 * 100. / eval as f64
    );
    Ok(())
}
