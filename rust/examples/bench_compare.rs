mod gpu_bench;
const GPU: rustygrad::Device = rustygrad::Device::Cuda;
fn main() -> rustygrad::Result<()> {
    gpu_bench::run()
}
