mod gpu_bench;
const DEVICE: rustygrad::Device = rustygrad::Device::Cuda;
fn main() -> rustygrad::Result<()> {
    gpu_bench::run()
}
