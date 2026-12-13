"""Compare warm CPU or GPU replay, including dispatch, against this checkout of tinygrad."""
import argparse, itertools, json, os, statistics, subprocess, tempfile, time
from pathlib import Path
import numpy as np
from tinygrad import Device, Tensor, TinyJit, Variable, dtypes

square = (1024, 1024)
cases = {
  'half256': ('half', (256, 256), (256, 256)),
  'half1024': ('half', square, square),
  'half_t': ('half_t', (512, 1024), (1536, 1024)),
  'float': ('float', square, square),
  'affine': ('affine', square, square),
  'rows': ('rows', square),
  'sum': ('sum', square),
  'softmax': ('softmax', square),
  'conv': ('conv', (8, 16, 28, 28), (32, 16, 3, 3)),
  'classifier': ('classifier', (64, 1, 28, 28), (16, 1, 5, 5), (32, 16, 3, 3), (800, 10)),
  'weight_grad': ('weight_grad', (512, 512), (512, 512)),
  'symbolic': ('symbolic', (64, 4096)),
}
ops = {
  'half': lambda x,y: x.matmul(y, dtype=dtypes.float),
  'half_t': lambda x,y: x.matmul(y.T, dtype=dtypes.float),
  'float': lambda x,y: x.matmul(y, dtype=dtypes.float),
  'affine': lambda x,y: (x*1.5+y).relu(),
  'rows': lambda x: x.sum(-1),
  'symbolic': lambda x,n: (x[:, :n]+1).sum(-1),
  'sum': lambda x: x.sum(),
  'softmax': lambda x: x.softmax(-1),
  'conv': lambda x,y: x.conv2d(y).relu(),
  'classifier': lambda x,w,v,h: x.conv2d(w).relu().max_pool2d().conv2d(v).relu().max_pool2d().flatten(1).matmul(h).softmax(-1),
  'weight_grad': lambda x,w: (x@w).relu().square().mean().gradient(w)[0],
}

def python_times(name, inputs, samples, repeats):
  @TinyJit
  def fn(*args): return ops[name](*args).realize()
  device = Device[backend]
  if name == "symbolic":
    bindings = [(*inputs, Variable("width", 1, 4096).bind(w)) for w in (17, 257, 1024, 4096)]
    calls = itertools.cycle(bindings)
    for _ in range(10): result = fn(*next(calls))
  else:
    for _ in range(10): result = fn(*inputs)
  device.synchronize()
  times = []
  for _ in range(samples):
    start = time.perf_counter_ns()
    if name == "symbolic":
      for _ in range(repeats): result = fn(*next(calls))
    else:
      for _ in range(repeats): result = fn(*inputs)
    device.synchronize()
    times.append((time.perf_counter_ns()-start)/1e3/repeats)
  if name == "symbolic": return times, np.stack([fn(*args).numpy().copy() for args in bindings])
  return times, result.numpy()

def rust_times(binary, name, tmp, args, reference):
  out = Path(tmp)/"result.npy"
  out.unlink(missing_ok=True)
  times = json.loads(subprocess.check_output([binary, name, tmp, str(args.samples), str(args.repeats)], text=True))
  result = np.load(out)
  # Different tiling and reduction order change low bits of floating point results.
  if result.shape != reference.shape or result.dtype != reference.dtype or result.dtype != np.float32:
    raise ValueError(f"{name} expected {reference.shape} {reference.dtype}, got {result.shape} {result.dtype}")
  atol = {'symbolic': 1e-3, 'sum': 2e-3, 'rows': 3e-5, 'softmax': 1e-8, 'affine': 2e-7, 'classifier': 1e-6, 'weight_grad': 1e-7}.get(name, 1e-4)
  np.testing.assert_allclose(result, reference, rtol=1e-5, atol=atol, equal_nan=False)
  return times, float(np.max(np.abs(result-reference)))

def compare(case, args):
  name, *shapes = cases[case]
  rng = np.random.default_rng(42)
  with tempfile.TemporaryDirectory() as tmp:
    inputs = []
    for i,shape in enumerate(shapes):
      x = rng.uniform(-1,1,shape).astype(np.float32)
      if name == "classifier" and i > 0: x *= (shape[0] if i == 3 else np.prod(shape[1:]))**-0.5
      if name.startswith("half"): x = x.astype(np.float16)
      np.save(Path(tmp)/f"{i}.npy", x.astype(np.float32))
      inputs.append(Tensor(x, device=backend).realize())
    py, reference = python_times(name, inputs, args.samples, args.repeats)
    baseline = ""
    if args.baseline:
      before, _ = rust_times(args.baseline, name, tmp, args, reference)
      baseline = f" {statistics.median(before):10.2f}"
    rs, error = rust_times(args.binary, name, tmp, args, reference)
    p, r = statistics.median(py), statistics.median(rs)
    print(f"{case:<12} {p:10.2f}{baseline} {r:10.2f} {p/r:8.2f}x {error:12.3g}", flush=True)
    return p/r

if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--samples', type=int, default=21)
  parser.add_argument('--repeats', type=int, default=10)
  parser.add_argument('--binary', type=Path, help='existing Rust benchmark executable, otherwise build it')
  parser.add_argument('--baseline', type=Path, help='also validate and time an earlier benchmark executable for this backend')
  parser.add_argument('--check-speed', action='store_true', help='exit with an error if any median exceeds Python')
  parser.add_argument('cases', nargs='*', help=', '.join(cases))
  args = parser.parse_args()
  if args.samples < 1 or args.repeats < 1: parser.error("samples and repeats must be positive")
  for case in args.cases:
    if case not in cases: parser.error(f"unknown case {case!r}")
  dev = os.getenv("DEV", "CUDA")
  if dev not in ("CPU", "CUDA", "HIP", "KFD+AMD"): parser.error("set DEV=CPU, CUDA, HIP or KFD+AMD")
  backend = dev if dev in ("CPU", "CUDA") else Device.DEFAULT
  if dev == "CPU":
    feature, example = "clang", "bench_cpu"
    os.environ["RUSTYGRAD_CPU"] = "clang"
  else: feature, example = ("cuda", "bench_compare") if dev == "CUDA" else ("rocm", "bench_rocm")
  if args.binary is None:
    subprocess.run(['cargo','build','--release','--features',feature,'--example',example], check=True)
    args.binary = Path(os.getenv('CARGO_TARGET_DIR', 'target'))/'release/examples'/example
  print(f"Median {dev} replay in us ({args.samples} samples of {args.repeats})")
  baseline = f" {'Baseline':>10}" if args.baseline else ""
  print(f"{'case':<12} {'Python':>10}{baseline} {'Rust':>10} {'Py/Rust':>9} {'max abs err':>12}")
  slower = [case for case in args.cases or cases if compare(case, args) < 1]
  if slower and args.check_speed: raise SystemExit(f"Slower than Python on {', '.join(slower)}")
