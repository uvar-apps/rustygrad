mod gpu_bench;
const DEVICE: rustygrad::Device = rustygrad::Device::Rocm;
fn main() -> rustygrad::Result<()> {
    gpu_bench::run()
}
