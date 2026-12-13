"""Shared tinygrad HCQ handle registration and ownership for native GPU adapters."""
import ctypes as ct, functools, struct
from tinygrad.device import Allocator, Buffer, BufferStorage, Compiled, MMIOInterface, host_of
from tinygrad.helpers import to_name
from tinygrad.uop.ops import Ops, UOp, UPat, PatternMatcher

class _Token:
  def __init__(self, dev, address): self.dev, self.address = dev, address
  def release(self):
    address, self.address = self.address, None
    if address: self.dev.check(self.dev.backend.rg_release(address))

class GPUAllocator(Allocator):
  def _storage(self, size, host=False, register=None):
    buf = (ct.c_size_t*3)()
    self.dev.check(self.dev.backend.rg_allocate(self.dev.ordinal, size, host, register, buf))
    return BufferStorage(buf[0], _Token(self.dev, buf[2]), MMIOInterface(buf[1], size) if buf[1] else None)
  def _alloc(self, size, options):
    if options.external_ptr: return BufferStorage(options.external_ptr)
    return self._storage(size, options.host or options.cpu_access)
  def _map(self, buf):
    if buf.device.split(":")[0] == self.dev.device.split(":")[0]: return BufferStorage(buf._buf)
    host = buf.get_storage().host
    if host is None: raise RuntimeError("expected host-visible memory")
    return self._storage(buf.nbytes, register=host.addr)
  def _offset(self, buf, size, offset): return buf + offset
  def _free(self, storage, options):
    if isinstance(storage.meta, _Token): storage.meta.release()
  def _unmap(self, storage): self._free(storage, None)

class GPUDevice(Compiled):
  def __init__(self, device, backend, arch):
    self.backend = backend
    self.ordinal = int(device.split(":")[1]) if ":" in device else 0
    slots = (ct.c_size_t*5)()
    self.check(self.backend.rg_device(self.ordinal, slots))
    self.context, self.streams, self._count = slots[0], slots[1:3], slots[4]
    super().__init__(device, GPUAllocator(self), None, arch=arch(slots[3]), props={"rustygrad": "1"})
    handles = Buffer(host_of(), 24, initial_value=struct.pack("QQQ", *slots[:3]))
    fn = self.backend.rg_stamp
    stamp = Buffer(host_of(), 8, opaque=BufferStorage(int.from_bytes(bytes(fn), "little"), fn))
    Compiled.link_bufs |= {to_name(device, "handles"): handles, to_name(device, "stamp"): stamp}
    Compiled.pm_link += PatternMatcher([(UPat(Ops.ALLOC, name="p").store(UPat(Ops.PROGRAM, name="prg")), lambda p, prg, d=self:
      p.store(UOp(Ops.BINARY, arg=d.function(prg.src[3].arg, prg.src[0].arg.function_name))) if p.device == d.device else None)])
  @functools.cache
  def function(self, lib, name):
    fn = ct.c_size_t()
    self.check(self.backend.rg_function(self.ordinal, *self.code_args(lib), name.encode(), ct.byref(fn)))
    return bytes(fn)
  def count(self): return self._count
  def _wait_signal(self, sig, value, timeout=None): self.check(self.backend.rg_sync(self.ordinal))

  def check(self, status):
    if status: raise RuntimeError(self.backend.rg_error().decode(errors="replace"))
  def code_args(self, lib): return (lib,)
