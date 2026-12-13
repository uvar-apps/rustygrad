"""Install before opening HIP, or load via pytest -p rust.rocm_backend."""
import ctypes as ct, functools, os
from dataclasses import replace
from pathlib import Path
from tinygrad.device import Device, select_renderer
from tinygrad.helpers import DEV
from tinygrad.renderer import Compiler, CompileError
from tinygrad.runtime import ops_hip
from rust.gpu_backend import GPUDevice

@functools.cache
def _backend():
  root = Path(__file__).resolve().parent.parent
  lib = ct.CDLL(str(root / os.getenv("CARGO_TARGET_DIR", "target") / "release/examples/librocm_backend.so"))
  word, ptr, string = ct.c_size_t, ct.c_void_p, ct.c_char_p
  for name, args, result in [
    ("error", [], string), ("device", [word, ptr], ct.c_int), ("sync", [word], ct.c_int),
    ("allocate", [word, word, ct.c_bool, ptr, ptr], ct.c_int), ("release", [ptr], ct.c_int),
    ("compile", [string, string, ptr], ct.c_int), ("disassemble", [ptr, word, ptr], ct.c_int),
    ("stamp", [ptr], None), ("free_text", [ptr], None), ("free_code", [ptr, word], None),
    ("function", [word, ptr, word, string, ptr], ct.c_int),
  ]:
    fn = getattr(lib, f"rg_{name}")
    fn.argtypes, fn.restype = args, result
  return lib

def _arch(ptr):
  try: return ct.string_at(ptr).decode()
  finally: _backend().rg_free_text(ptr)

class RustCompiler(Compiler):
  def __init__(self, arch):
    super().__init__(f"rust_hip_freestanding_{arch}")
    self.arch = arch
  def compile(self, src):
    if "\0" in src: raise CompileError("embedded NUL in HIP source")
    result = (ct.c_size_t*2)()
    if _backend().rg_compile(self.arch.encode(), src.encode(), result):
      raise CompileError(_backend().rg_error().decode(errors="replace"))
    try: return ct.string_at(*result)
    finally: _backend().rg_free_code(*result)
  def disassemble(self, lib):
    out = ct.c_void_p()
    if _backend().rg_disassemble(lib, len(lib), ct.byref(out)): raise RuntimeError(_backend().rg_error().decode(errors="replace"))
    try: print(ct.string_at(out).decode())
    finally: _backend().rg_free_text(out)

class HIPRenderer(ops_hip.HIPRenderer):
  def __init__(self, target):
    super().__init__(target, use_hipcc=True)
    self.compiler = RustCompiler(target.arch)

class HIPDevice(GPUDevice):
  launch_end = 3
  renderers = [HIPRenderer]
  def __init__(self, device): super().__init__(device, _backend(), _arch)
  def code_args(self, lib): return lib, len(lib)

def install():
  if ops_hip.HIPDevice is HIPDevice: return
  if any(k.split(":")[0] == "HIP" for k in Device._opened_devices): raise RuntimeError("install the Rust backend before opening HIP")
  _backend()
  DEV.value = [replace(t, props=",".join(filter(None, (t.props, "rustygrad=1")))) if t.device=="HIP" and t.arch else t for t in DEV.value]
  ops_hip.HIPDevice = HIPDevice
  Device.get_class.cache_clear()
  select_renderer.cache_clear()

def pytest_configure(config): install()
