"""Opt in before opening CUDA, or use pytest -p rust.cuda_backend.

The original Python frontend, graph scheduler and command encoder use the Rust
CUDA runtime's contexts, streams, allocator, compilers and function handles.
"""
import ctypes as ct, functools, os, struct
from dataclasses import replace
from pathlib import Path
from tinygrad.device import Allocator, Buffer, BufferStorage, Compiled, Device, MMIOInterface, host_of, select_renderer
from tinygrad.helpers import DEV, to_name
from tinygrad.renderer import Compiler, CompileError
from tinygrad.runtime import ops_cuda
from tinygrad.uop.ops import Ops, UOp, UPat, PatternMatcher

@functools.cache
def _backend():
  root = Path(__file__).resolve().parent.parent
  lib = ct.CDLL(str(root / os.getenv("CARGO_TARGET_DIR", "target") / "release/examples/libcuda_backend.so"))
  word, ptr, string = ct.c_size_t, ct.c_void_p, ct.c_char_p
  for name, args, result in [
    ("error", [], string), ("device", [word, ptr], ct.c_int), ("sync", [word], ct.c_int),
    ("allocate", [word, word, ct.c_bool, ptr, ptr], ct.c_int), ("release", [ptr], ct.c_int),
    ("compile", [string, ct.c_uint32, string, ptr], ct.c_int), ("disassemble", [string, string, ptr], ct.c_int),
    ("stamp", [ptr], None), ("free_text", [ptr], None),
    ("function", [word, string, string, ptr], ct.c_int),
  ]:
    f = getattr(lib, f"rg_{name}")
    f.argtypes, f.restype = args, result
  return lib

def _check(status):
  if status: raise RuntimeError(_backend().rg_error().decode(errors="replace"))

class _Token:
  def __init__(self, address): self.address = address
  def release(self):
    address, self.address = self.address, None
    if address: _check(_backend().rg_release(address))

class CUDAAllocator(Allocator):
  def _storage(self, size, host=False, register=None):
    buf = (ct.c_size_t*3)()
    _check(_backend().rg_allocate(self.dev.ordinal, size, host, register, buf))
    return BufferStorage(buf[0], _Token(buf[2]), MMIOInterface(buf[1], size) if buf[1] else None)
  def _alloc(self, size, options):
    if options.external_ptr: return BufferStorage(options.external_ptr)
    return self._storage(size, options.host or options.cpu_access)
  def _map(self, buf):
    if buf.device.split(":")[0] == "CUDA": return BufferStorage(buf._buf)
    host = buf.get_storage().host
    if host is None: raise RuntimeError("expected host-visible memory")
    return self._storage(buf.nbytes, register=host.addr)
  def _offset(self, buf, size, offset): return buf + offset
  def _free(self, storage, options):
    if isinstance(storage.meta, _Token): storage.meta.release()
  def _unmap(self, storage): self._free(storage, None)

class RustCompiler(Compiler):
  def __init__(self, arch, mode):
    super().__init__(f"rust_cuda_{arch}_{mode}")
    self.arch, self.mode = arch, mode
  def compile(self, src):
    if "\0" in src: raise CompileError("embedded NUL in CUDA source")
    out = ct.c_void_p()
    try: _check(_backend().rg_compile(self.arch.encode(), self.mode, src.encode(), ct.byref(out)))
    except RuntimeError as e: raise CompileError(str(e)) from e
    try: return ct.string_at(out)
    finally: _backend().rg_free_text(out)
  def disassemble(self, lib):
    out = ct.c_void_p()
    try:
      _check(_backend().rg_disassemble(self.arch.encode(), lib, ct.byref(out)))
      print(ct.string_at(out).decode())
    except RuntimeError as e: print(f"Failed to generate SASS: {e}")
    finally:
      if out.value: _backend().rg_free_text(out)

class CUDARenderer(ops_cuda.CUDARenderer):
  def __init__(self, target):
    super().__init__(target)
    self.compiler = RustCompiler(target.arch, 0)

class NVCCRenderer(ops_cuda.NVCCRenderer):
  def __init__(self, target):
    super().__init__(target)
    self.compiler = RustCompiler(target.arch, 1)

class PTXRenderer(ops_cuda.PTXRenderer):
  # Use tinygrad's range reduction for sine. PTX has no double-precision
  # sin, lg2 or ex2 instruction. The frontend decomposes unsupported ops.
  code_for_op = {op: fn for op, fn in ops_cuda.PTXRenderer.code_for_op.items() if op not in (Ops.SIN, Ops.LOG2, Ops.EXP2)}
  code_for_op[Ops.SQRT] = lambda d,a,dt,name: f"sqrt.rn.{name} {d}, {a};"
  code_for_op[Ops.RECIP] = lambda d,a,dt,name: f"rcp.rn.{name} {d}, {a};"
  def __init__(self, target):
    super().__init__(target)
    self.compiler = RustCompiler(target.arch, 2)

class CUDADevice(Compiled):
  launch_end = 0
  renderers = [CUDARenderer, PTXRenderer, NVCCRenderer]
  def __init__(self, device):
    self.ordinal = int(device.split(":")[1]) if ":" in device else 0
    slots = (ct.c_size_t*5)()
    _check(_backend().rg_device(self.ordinal, slots))
    self.context, self.streams, self._count = slots[0], slots[1:3], slots[4]
    super().__init__(device, CUDAAllocator(self), None, arch=f"sm_{slots[3]}", props={"rustygrad": "1"})
    handles = Buffer(host_of(), 24, initial_value=struct.pack("QQQ", *slots[:3]))
    fn = _backend().rg_stamp
    stamp = Buffer(host_of(), 8, opaque=BufferStorage(int.from_bytes(bytes(fn), "little"), fn))
    Compiled.link_bufs |= {to_name(device, "handles"): handles, to_name(device, "stamp"): stamp}
    Compiled.pm_link += PatternMatcher([(UPat(Ops.ALLOC, name="p").store(UPat(Ops.PROGRAM, name="prg")), lambda p, prg, d=self:
      p.store(UOp(Ops.BINARY, arg=d.function(prg.src[3].arg, prg.src[0].arg.function_name))) if p.device == d.device else None)])
  @functools.cache
  def function(self, lib, name):
    fn = ct.c_size_t()
    _check(_backend().rg_function(self.ordinal, lib, name.encode(), ct.byref(fn)))
    return bytes(fn)
  def count(self): return self._count
  def _wait_signal(self, sig, value, timeout=None): _check(_backend().rg_sync(self.ordinal))

def install():
  if ops_cuda.CUDADevice is CUDADevice: return
  if any(k.split(":")[0] == "CUDA" for k in Device._opened_devices): raise RuntimeError("install the Rust backend before opening CUDA")
  _backend()
  # The schedule cache includes target properties. Explicit architectures
  # bypass device discovery, so tag those targets here too.
  DEV.value = [replace(t, props=",".join(filter(None, (t.props, "rustygrad=1")))) if t.device=="CUDA" and t.arch else t for t in DEV.value]
  ops_cuda.CUDADevice = CUDADevice
  Device.get_class.cache_clear()
  select_renderer.cache_clear()

def pytest_configure(config): install()
