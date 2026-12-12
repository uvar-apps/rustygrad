"""Regenerate rust/COVERAGE.md from Python introspection and rustdoc output."""
from pathlib import Path
import os, re, subprocess
from tinygrad import Tensor, nn
from tinygrad.nn.onnx import onnx_ops

root = Path(__file__).resolve().parent.parent
docs = root / os.getenv("CARGO_TARGET_DIR", "target") / "doc" / "rustygrad"
subprocess.run(["cargo", "doc", "--all-features", "--no-deps"], cwd=root, check=True)

def methods(name):
  return set(re.findall(r'id="method\.([a-zA-Z0-9_]+)"', (docs/f"struct.{name}.html").read_text()))

def rust_items(path):
  return {p.name.split('.')[1] for p in (docs/path).glob("*.*.html") if p.name.split('.')[0] in {"struct","fn","type","trait","enum"}}

def public(module):
  return {n for n, obj in vars(module).items() if not n.startswith('_') and callable(obj) and getattr(obj, "__module__", "") == module.__name__}

def fmt(names):
  return ', '.join(f"`{n}`" for n in sorted(names)) or 'None'

def report(name, py, rs):
  matched = sorted(py & rs)
  return [f"## {name}", "", f"Found related Rust names for {len(matched)} of {len(py)} Python entries.", "",
          "### Unmatched", "", fmt(py-rs), "", "### Related names", "", fmt(matched), ""]

tensor = {n for n in dir(Tensor) if not n.startswith('_') and (callable(getattr(Tensor,n)) or isinstance(getattr(Tensor,n), property))}
rust = methods('Tensor') | methods('Generator')
# Rust Clone shares storage and history, unlike Tensor.clone.
rust -= {'clone'}
aliases = {'clone':'clone_to','T':'t', 'eq':'equal', 'where':'where_cond', 'mod':'modulo',
           'tolist':'to_vec', 'data':'to_bytes', 'manual_seed':'manual_seed'}
rust |= {k for k,v in aliases.items() if v in rust}
layers = rust_items('nn')
runtimes = {p.stem[4:] for p in (root/'tinygrad/runtime').glob('ops_*.py')}
devices = set(re.findall(r'id="variant\.([a-zA-Z0-9_]+)"',(docs/'enum.Device.html').read_text()))
lines = ["# Port inventory", "", "Regenerate from the repository root with `python -m rust.inventory`.",
         "", "This inventory compares public names with rustdoc, including Rust operators, generator methods and a few explicit name mappings. "
         "A related name can have different arguments, defaults, numerical behavior or supported modes. "
         "These counts do not measure feature completeness. See [compatibility and gaps](COMPATIBILITY.md) and "
         "[the comparison tests](tests/parity.rs) for actual numerical checks.",
         "", "This report covers the surfaces listed below. It excludes Python special methods, internal IR and rewrite rules, "
         "compiler optimizations, device internals, graph scheduling, distributed execution, the visualizer, model code and examples.", ""]
lines += report("Tensor", tensor, rust)
lines += report("Neural network layers", public(nn), layers)
lines += report("Optimizers", public(nn.optim), {n for n in public(nn.optim) if n.lower() in {s.lower() for s in rust_items("nn/optim")}})
lines += report("State", public(nn.state), rust_items("nn/state"))
lines += report("Datasets", public(nn.datasets), {s.lower() for s in rust_items("nn/datasets")})
# Operator labels in the dispatcher are internal. Check quoted names in the runner source separately.
ops = {name for p in (root/'rust/src/nn/onnx').glob('*.rs') for name in re.findall(r'"([A-Z][A-Za-z0-9]+)"', p.read_text())}
lines += ["For ONNX, this check matches quoted operator names in the Rust runner source. It does not test execution or opset coverage.", ""]
lines += report("ONNX operators", set(onnx_ops), ops)
lines += report("Runtime modules", runtimes, {s.lower() for s in devices})
(root/'rust/COVERAGE.md').write_text('\n'.join(lines))
