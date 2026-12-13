mod gpu_bench;
const GPU: rustygrad::Device = rustygrad::Device::Rocm;
fn main() -> rustygrad::Result<()> {
    gpu_bench::run()
}
