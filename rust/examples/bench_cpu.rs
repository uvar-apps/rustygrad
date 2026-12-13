mod gpu_bench;
const DEVICE: rustygrad::Device = rustygrad::Device::Cpu;
fn main() -> rustygrad::Result<()> {
    gpu_bench::run()
}
