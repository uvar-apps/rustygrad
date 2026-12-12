"""Compare warm CUDA TinyJit replay, including dispatch, against this checkout of tinygrad."""
import argparse, json, os, statistics, subprocess, tempfile, time
from pathlib import Path
import numpy as np
from tinygrad import Device, Tensor, TinyJit, dtypes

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
}
ops = {
  'half': lambda x,y: x.matmul(y, dtype=dtypes.float),
  'half_t': lambda x,y: x.matmul(y.T, dtype=dtypes.float),
  'float': lambda x,y: x.matmul(y, dtype=dtypes.float),
  'affine': lambda x,y: (x*1.5+y).relu(),
  'rows': lambda x: x.sum(-1),
  'sum': lambda x: x.sum(),
  'softmax': lambda x: x.softmax(-1),
  'conv': lambda x,y: x.conv2d(y).relu(),
  'classifier': lambda x,w,v,h: x.conv2d(w).relu().max_pool2d().conv2d(v).relu().max_pool2d().flatten(1).matmul(h).softmax(-1),
  'weight_grad': lambda x,w: (x@w).relu().square().mean().gradient(w)[0],
}

def python_times(name, inputs, samples, repeats):
  @TinyJit
  def fn(*args): return ops[name](*args).realize()
  device = Device["CUDA"]
  for _ in range(10): result = fn(*inputs)
  device.synchronize()
  times = []
  for _ in range(samples):
    start = time.perf_counter_ns()
    for _ in range(repeats): result = fn(*inputs)
    device.synchronize()
    times.append((time.perf_counter_ns()-start)/1e3/repeats)
  return times, result.numpy()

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
      inputs.append(Tensor(x, device="CUDA").realize())
    py, reference = python_times(name, inputs, args.samples, args.repeats)
    rs = json.loads(subprocess.check_output([args.binary, name, tmp, str(args.samples), str(args.repeats)], text=True))
    result = np.load(Path(tmp)/"result.npy")
    # Different tiling and reduction order change low bits of floating point results.
    assert result.shape == reference.shape and result.dtype == reference.dtype == np.float32
    atol = {'sum': 2e-3, 'rows': 3e-5, 'softmax': 1e-8, 'affine': 2e-7, 'classifier': 1e-6, 'weight_grad': 1e-7}.get(name, 1e-4)
    np.testing.assert_allclose(result, reference, rtol=1e-5, atol=atol, equal_nan=False)
    p, r = statistics.median(py), statistics.median(rs)
    print(f"{case:<12} {p:10.2f} {r:10.2f} {p/r:8.2f}x {np.max(np.abs(result-reference)):12.3g}", flush=True)

if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--samples', type=int, default=21)
  parser.add_argument('--repeats', type=int, default=10)
  parser.add_argument('--binary', type=Path)
  parser.add_argument('cases', nargs='*', help=', '.join(cases))
  args = parser.parse_args()
  if args.samples < 1 or args.repeats < 1: parser.error("samples and repeats must be positive")
  if args.binary is None:
    subprocess.run(['cargo','build','--release','--features','cuda','--example','bench_compare'], check=True)
    args.binary = Path(os.getenv('CARGO_TARGET_DIR', 'target'))/'release/examples/bench_compare'
  print(f"Median CUDA replay in us ({args.samples} samples of {args.repeats})")
  print(f"{'case':<12} {'Python':>10} {'Rust':>10} {'Py/Rust':>9} {'max abs err':>12}")
  for case in args.cases or cases: compare(case, args)
