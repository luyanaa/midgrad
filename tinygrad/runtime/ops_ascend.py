from __future__ import annotations
import ctypes, time
import hashlib, functools, os, re, struct
from tinygrad.device import Allocator, Buffer, BufferSpec, BufferStorage, Compiled, HostAllocator, Program
from tinygrad.dtype import dtypes
from tinygrad.helpers import getenv, prod, mv_address
from tinygrad.renderer.cce import CCERenderer, CCEAscendCRenderer, cube_tile
from tinygrad.runtime.support import cce_arch

# Ascend (CANN) backend, phase 1.
#
# Kernels are rendered as ccec CCE ([aicore]) source, compiled to a relocatable ELF object by ccec
# and launched through the CANN runtime (libruntime.so, the rt* API): rtDevBinaryRegister with
# RT_DEV_BINARY_MAGIC_ELF_AIVEC, one rtFunctionRegister per kernel symbol, then rtKernelLaunch with
# the packed parameter buffer.
#
# A_MOCK=1 allocates host memory and only emits and compiles the kernels: a whole tinygrad graph
# runs, every kernel becomes a real ELF built by ccec, and nothing is dispatched to a device.

ASCEND_HOMES = ("ASCEND_HOME_PATH", "ASCEND_TOOLKIT_HOME", "ASCEND_AICPU_PATH")

def find_ascend_home():
  import pathlib
  for k in ASCEND_HOMES:
    if (v:=getenv(k, "")) and (pathlib.Path(v)/"lib64").is_dir(): return pathlib.Path(v)
  for p in (pathlib.Path("/usr/local/Ascend/ascend-toolkit/latest"), *sorted(pathlib.Path("/usr/local/Ascend/ascend-toolkit").glob("*"))):
    for sub in ("", "aarch64-linux", "x86_64-linux"):
      if (p/sub/"lib64").is_dir(): return p/sub
  raise RuntimeError("no CANN toolkit found, set ASCEND_HOME_PATH")

def lib_dir() -> str: return str(find_ascend_home()/"lib64")

RT_MEMORY_HBM = 0x2
RT_MEMCPY_HOST_TO_DEVICE, RT_MEMCPY_DEVICE_TO_HOST = 1, 2
RT_DEV_BINARY_MAGIC_ELF_AIVEC = 0x41415246  # "AARF": what the runtime checks to pick the vector core
RT_DEV_BINARY_MAGIC_ELF = 0x43554245        # "CUBE"

RT_DEV_BINARY_MAGIC_ELF_AICUBE = 0x41494343  # "AICC": a cube kernel image
RT_DEV_BINARY_MAGIC_ELF_AICPU = 0x41415243   # "AARC": an AICPU kernel image

def binary_magic(p, override:int = 0) -> int:
  """Which magic to hand rtDevBinaryRegister.

  AARF says "this ELF is vector-core code" and is what a part with a separate VectorCore wants. On a
  coupled core (dav-m100: one AICore, no VectorCore) the driver may instead expect the plain ELF magic,
  and a fused cube+vector kernel would want it too -- but that is a guess we can not check without a
  card, so the default stays AARF (what every probe here builds). A_MAGIC picks: aivec (AARF), cube
  (CUBE), aicube (AICC), aicpu (AARC), or auto (by coupling).
  """
  if override: return override
  mode = os.environ.get("A_MAGIC", "aivec").strip().lower()
  if mode in ("cube", "elf"): return RT_DEV_BINARY_MAGIC_ELF
  if mode == "aicube": return RT_DEV_BINARY_MAGIC_ELF_AICUBE
  if mode == "aicpu": return RT_DEV_BINARY_MAGIC_ELF_AICPU
  if mode == "auto": return RT_DEV_BINARY_MAGIC_ELF if p.coupling == "coupled" else RT_DEV_BINARY_MAGIC_ELF_AIVEC
  if mode in ("aivec", "", "aarf"): return RT_DEV_BINARY_MAGIC_ELF_AIVEC
  raise RuntimeError(f"ASCEND: A_MAGIC={mode!r} is not one of aivec / cube / aicube / aicpu / auto")

class rtDevBinary_t(ctypes.Structure):
  _fields_ = [("magic", ctypes.c_uint32), ("version", ctypes.c_uint32), ("data", ctypes.c_void_p), ("length", ctypes.c_uint64)]

@functools.cache
def runtime_lib() -> ctypes.CDLL:
  lib = ctypes.CDLL(f"{lib_dir()}/libruntime.so", mode=ctypes.RTLD_GLOBAL)
  sig:dict[str, list] = {
    "rtSetDevice": [ctypes.c_int],
    "rtStreamCreate": [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int],
    "rtStreamSynchronize": [ctypes.c_void_p],
    "rtStreamDestroy": [ctypes.c_void_p],
    "rtMalloc": [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint64, ctypes.c_int, ctypes.c_uint16],
    "rtFree": [ctypes.c_void_p],
    "rtMemcpy": [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int],
    "rtDevBinaryRegister": [ctypes.POINTER(rtDevBinary_t), ctypes.POINTER(ctypes.c_void_p)],
    "rtDevBinaryUnRegister": [ctypes.c_void_p],
    "rtFunctionRegister": [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p, ctypes.c_uint32],
    "rtKernelLaunch": [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p],
    "rtGetDeviceCount": [ctypes.POINTER(ctypes.c_uint32)],
  }
  for name, argtypes in sig.items(): getattr(lib, name).argtypes, getattr(lib, name).restype = argtypes, ctypes.c_int
  return lib

# the runtime's own names for the codes we are likely to meet (rt_error_codes.h), so a failure says
# "the vector core faulted" instead of 507035
RT_ERRORS = {
  507000: "runtime internal error", 507001: "ts internal error", 507002: "stream task full",
  507015: "aicore exception", 507016: "aicore trap exception", 507017: "aicpu timeout",
  507018: "aicpu exception", 507024: "kernel unregistering", 507027: "kernel lookup failed",
  507028: "kernel registered twice", 507033: "device setup error", 507034: "vector core timeout",
  507035: "vector core exception", 507036: "vector core trap exception", 507042: "aic trap read overflow",
  507043: "aic trap write overflow", 507044: "aiv trap read overflow", 507045: "aiv trap write overflow",
  507046: "stream sync timed out", 507047: "event sync timed out", 507052: "copy data failed",
  507053: "device memory error", 507899: "driver internal error",
}

def rt(call:str, *args) -> int:
  rc = getattr(runtime_lib(), call)(*args)
  if rc != 0:
    raise RuntimeError(f"ASCEND: {call} returned {rc}" + (f" ({RT_ERRORS[rc]})" if rc in RT_ERRORS else ""))
  return rc

def flag(name:str) -> bool:
  """Read a boolean A_* switch straight from the environment.

  `getenv` is functools.cache'd (a value read once sticks for the process) and parses its default, so an
  empty A_MOCK would raise instead of meaning "off". `bool("0")` is True, which would quietly turn a card
  run into emit-only, hence the explicit list.
  """
  return os.environ.get(name, "").strip().lower() not in ("", "0", "false", "no")

def device_count() -> int:
  n = ctypes.c_uint32(0)
  return 0 if rt("rtGetDeviceCount", ctypes.byref(n)) else n.value

class AscendAllocator(Allocator):
  """HBM through rtMalloc. Device memory is not host mappable, data moves with rtMemcpy.

  A storage in this fork carries its address in `buf` (there is no `va_addr`), and the allocator hooks are
  handed the *storage*, not the Buffer: `_copyin(dest._buf, mv)` in engine/realize.py. There is
  deliberately no `_as_buffer`: Buffer.as_memoryview() treats its presence as "device memory is host
  mappable", and for HBM the honest answer is the generic path (an NPY buffer plus `_copyout`).
  """
  def _alloc(self, size:int, options:BufferSpec) -> BufferStorage:
    ptr = ctypes.c_void_p()
    rt("rtMalloc", ctypes.byref(ptr), ctypes.c_uint64(max(size, 1)), ctypes.c_int(RT_MEMORY_HBM), ctypes.c_uint16(0))
    return BufferStorage(ptr.value)
  def _free(self, storage:BufferStorage, options:BufferSpec): rt("rtFree", ctypes.c_void_p(storage.buf))
  # Buffer._buf is the address (`get_storage().buf`), so copyin/copyout/offset take plain ints -- the same
  # shape ops_cuda.py uses. Only _free sees the whole storage.
  def _offset(self, buf:int, size:int, offset:int) -> int: return buf + offset  # HBM is flat: views are a shift
  # The copies go on the *same* stream as the kernels, which is the whole point: `rtMemcpy` is the
  # synchronous form and it synchronizes the default stream, not ours, so a kernel could start while its
  # input was still in flight. Measured on a 310B1, that is not theoretical -- the fp32 matmul came back
  # 2e-01..1.0 wrong (or all zeros) at 96x96x96 and at k>=384, always on the first launch at a shape,
  # and never when the inputs were realized a step earlier. With rtMemcpyAsync on our stream the same
  # sweep is exact at every shape (see extra/ascend/ARCHS.md).
  def _copyin(self, dest:int, src:memoryview):
    rt("rtMemcpyAsync", ctypes.c_void_p(dest), ctypes.c_uint64(src.nbytes), ctypes.c_void_p(mv_address(src)),
       ctypes.c_uint64(src.nbytes), ctypes.c_int(RT_MEMCPY_HOST_TO_DEVICE), ctypes.c_void_p(self.dev.stream))
  def _copyout(self, dest:memoryview, src:int):
    # a copy-out is read by the host as soon as this returns, so this one does have to wait -- and it waits
    # on our stream, which also drains every kernel queued in front of it
    rt("rtMemcpyAsync", ctypes.c_void_p(mv_address(dest)), ctypes.c_uint64(dest.nbytes), ctypes.c_void_p(src),
       ctypes.c_uint64(dest.nbytes), ctypes.c_int(RT_MEMCPY_DEVICE_TO_HOST), ctypes.c_void_p(self.dev.stream))
    rt("rtStreamSynchronize", ctypes.c_void_p(self.dev.stream))

def pack_params(args, signature) -> bytes:
  """The launch arguments as one flat block, one slot per kernel parameter.

  This is the shape the C samples use (`void* args[] = {d_x, d_y, d_z}; rtKernelLaunch(..., args, sizeof(args), ...)`):
  a buffer parameter is 8 bytes of device address, a scalar parameter is its value. The address comes from
  storage's `buf` -- `get_buf()` hands back the BufferStorage, not an int. A scalar is packed by its
  dtype, not cast to int, so a float parameter keeps its bit pattern.
  """
  buf = bytearray()
  for (_, addrspace, dt, _), v in zip(signature, args):
    if addrspace.name == "ALU": buf += struct.pack("<" + dt.fmt, v)
    else: buf += struct.pack("Q", int(getattr(v, "buf", v)))
  return bytes(buf)

class AscendProgram(Program['AscendDevice']):
  def __init__(self, dev:'AscendDevice', obj, links=None):
    self.dev, self.name, self.signature = dev, obj.name, obj.signature
    # An unrolled kernel covers several tinygrad blocks per block and says so in its own symbol name
    # (`<name>__b<blocks>`), which is how the launch knows to ship `blocks` rather than tinygrad's grid.
    # Read it back out of the ELF's string table: a side channel between renderer and runtime could drift,
    # the symbol cannot (rtFunctionRegister looks the kernel up by exactly this string).
    # The renderer also mangles a hash of the body into the symbol (see cce.kernel_symbol): tinygrad names a
    # kernel after its shape, so two different bodies would share one name and the second registration would
    # launch the first one's code. Read the real symbol back out of the ELF's string table -- rtFunctionRegister
    # looks the kernel up by exactly this string, so it is the only trustworthy channel.
    hit = re.search(re.escape(obj.name.encode()) + rb"(_[0-9a-f]{8})?(__s\d+)?(__b\d+)?\x00", obj.lib)
    self.symbol = hit.group(0)[:-1].decode() if hit else obj.name
    # `__b<blocks>`: an unrolled kernel covers several tinygrad blocks per block and says so in its own name,
    # which is how the launch knows to ship `blocks` rather than tinygrad's grid.
    self.blocks = int(m.group(1)) if (m:=re.search(r"__b(\d+)$", self.symbol)) is not None else None
    # `__s<bytes>` asks the runtime for a scratch pointer of that size, appended after the kernel's own
    # arguments. Same side channel, same reason: the renderer knows how much scratch a kernel needs and
    # tinygrad only packs the buffers it knows about, so the number travels in the symbol. A hand-written
    # kernel (extra/ascend/cube_graph.py) names itself, so the suffix can sit anywhere in the symbol.
    if (m:=re.search(r"__s(\d+)", self.symbol)) is not None: self.scratch = int(m.group(1))
    else:
      self.scratch = 0
    self.stub = dev.register_kernel(self.symbol, obj.lib)

  def __call__(self, *args, global_size:tuple[int,int,int]=(1,1,1), local_size:tuple[int,int,int]=(1,1,1), wait=False, timeout=None) -> float|None:
    buf, grid = pack_params(args, self.signature), int(prod(global_size))
    if self.scratch: buf += struct.pack("Q", self.dev.scratch(self.scratch))
    # `asked` is what tinygrad wanted, `blocks` what this launch carries: an unrolled kernel ships its own
    # count (each block then covers several tinygrad blocks), and A_GRID can clamp it to the cores.
    blocks, asked = (self.blocks or grid), grid
    if (cap:=self.dev.grid_cap()) and blocks > cap: blocks = cap
    if blocks > 65535: raise RuntimeError(f"ASCEND: {blocks} blocks in one launch, tiling is phase 2")
    self.dev.check_grid(asked, blocks)
    cbuf = ctypes.create_string_buffer(buf, len(buf))
    rt("rtKernelLaunch", ctypes.c_void_p(self.stub), ctypes.c_uint32(blocks), ctypes.cast(cbuf, ctypes.c_void_p), ctypes.c_uint32(len(buf)),
       None, ctypes.c_void_p(self.dev.stream))
    # same bookkeeping the emit-only path does, so a run on a card can report blocks per launch too
    self.dev.launches.append((self.name, blocks, len(buf)))
    del self.dev.launches[:-1024]
    if wait:
      # The return value is the kernel time tinygrad expects (seconds), and BEAM is the caller that needs it:
      # `time_call` asserts on a `None` here, so every BEAM candidate used to time as `inf` and the search
      # could never pick one (measured: `run infs` on every candidate on a dav-m300). What is measured is the
      # drain after the launch -- host enqueue is ~66us and constant across candidates, device time is not.
      t0 = time.perf_counter()
      rt("rtStreamSynchronize", ctypes.c_void_p(self.dev.stream))
      return time.perf_counter() - t0
    return None

class MockAscendProgram(Program['AscendDevice']):
  """Emit-only: the kernel was rendered and built into a real ELF before this object exists."""
  def __init__(self, dev:'AscendDevice', obj, links=None):
    self.dev, self.name, self.signature, self.nbytes = dev, obj.name, obj.signature, len(obj.lib)
    hit = re.search(re.escape(obj.name.encode()) + rb"__b(\d+)\x00", obj.lib)
    self.blocks = int(hit.group(1)) if hit else None

  def __call__(self, *args, global_size:tuple[int,int,int]=(1,1,1), local_size:tuple[int,int,int]=(1,1,1), wait=False, timeout=None) -> float|None:
    blocks, asked = (self.blocks or int(prod(global_size))), int(prod(global_size))
    if (cap:=self.dev.grid_cap()) and blocks > cap: blocks = cap   # same clamp the card path uses
    self.dev.check_grid(asked, blocks)
    self.dev.launches.append((self.name, blocks, self.nbytes))
    return None

class AscendDevice(Compiled):
  # selection is by trial: CCERenderer refuses the ascendc tier, CCEAscendCRenderer refuses everything
  # else, so the arch decides which emitter runs. A_ASCENDC=1 forces AscendC where both work.
  renderers = [CCEAscendCRenderer, CCERenderer] if getenv("A_ASCENDC", 0) else [CCERenderer, CCEAscendCRenderer]
  _scratch: dict[tuple[str, int], int] = {}   # (device name, bytes) -> address, kept for the life of the process

  def __init__(self, device:str=""):
    # emit-only unless explicitly asked for, so a machine without a driver never silently picks this device
    self.mock = flag("A_MOCK")
    self.launches:list[tuple[str, int, int]] = []  # (kernel, blocks, elf bytes), only filled in mock
    self.warned:set[str] = set()                   # one-shot diagnostics, so a hot loop does not spam
    self.binaries:dict[tuple[str, str], int] = {}
    self.stream = None
    self._keep:list = []
    # fail at open with one readable reason, instead of a "no renderer available" ExceptionGroup at
    # the first kernel: for an unsupported core the reason is the only useful part
    prof = self.arch_info = cce_arch.arch(arch := getenv("A_ARCH", "dav-m100"))
    try: prof.require_vectors()
    except cce_arch.ArchNotSupported as raw_err:
      try: prof.require_ascendc()
      except cce_arch.ArchNotSupported as asm_err: raise RuntimeError(f"ASCEND: {arch} can not be targeted.\n  - {raw_err}\n  - {asm_err}") from None
    if self.mock: return super().__init__(device, HostAllocator(self), MockAscendProgram, arch=arch)
    if getenv("A_CUBE_MM", 0):
      # the cube hook lives in extra/ascend and needs a live device, so it is imported here rather than at
      # module import: that would be a cycle, and a machine without the extra is still a valid Ascend device
      try:
        from extra.ascend.cube_tensor import install_matmul_hook
        install_matmul_hook()
      except Exception as e:
        raise RuntimeError(f"ASCEND: A_CUBE_MM=1 but the cube hook did not install: {e}") from e
    if not os.path.exists("/dev/davinci_manager"): raise RuntimeError("ASCEND: no /dev/davinci_manager, use A_MOCK=1 to compile without a device")
    rt("rtSetDevice", ctypes.c_int(int(device.split(":")[1]) if ":" in device else 0))
    stream = ctypes.c_void_p()
    rt("rtStreamCreate", ctypes.byref(stream), ctypes.c_int(0))
    # keep the handle itself: c_void_p(c_void_p(...)) is a TypeError ("cannot be converted to pointer")
    self.stream = stream.value
    super().__init__(device, AscendAllocator(self), AscendProgram, arch=arch)

  def scratch(self, size:int) -> int:
    """A device buffer of `size` bytes for kernels that need somewhere to put a tile mid-kernel.

    Cached by size and never freed: the kernel that asked for it is cached too (tinygrad compiles once per
    shape), so the second call must get a buffer that is still alive. A bump allocator inside one block would
    save the small allocation and cost the bookkeeping; the card's allocator is not the bottleneck here.
    """
    key = (self.device, size)
    if (hit := AscendDevice._scratch.get(key)) is None:
      ptr = ctypes.c_void_p()
      rt("rtMalloc", ctypes.byref(ptr), ctypes.c_uint64(size), ctypes.c_int(RT_MEMORY_HBM), ctypes.c_uint16(0))
      AscendDevice._scratch[key] = hit = ptr.value
    return hit

  def register_kernel(self, name:str, lib:bytes) -> int:
    """The stub for one ELF, cached on the *binary*, not on the name.

    tinygrad names a kernel after its shape pattern (`r_32_4`) and lets two different bodies share that
    name -- it is safe there because the program cache keys on the source. Here the name is the symbol the
    runtime looks up, so caching on it meant the second kernel silently launched the first one's code:
    measured on a 310B1, `mean()` returned the sum, and an MLP's loss and gradients were wrong for the
    same reason. The ELF bytes are the identity that matters.
    """
    key = (name, hashlib.sha256(lib).hexdigest()[:16])
    if (stub:=self.binaries.get(key)) is not None: return stub
    buf = ctypes.create_string_buffer(lib, len(lib))
    # a cube matmul is AIC code and has to be registered as such: the default (AARF) sends it to the vector
    # core, and the card answers with 507035 (vector core exception) and a buffer that was never written.
    # The name says which it is -- the same name the renderer read the tile off.
    magic = RT_DEV_BINARY_MAGIC_ELF if cube_tile(name) is not None else binary_magic(self.arch_info)
    if magic != RT_DEV_BINARY_MAGIC_ELF_AIVEC and "magic" not in self.warned:
      self.warned.add("magic")
      print(f"ASCEND: registering {name} with magic 0x{magic:08x} "
            f"({'CUBE' if magic == RT_DEV_BINARY_MAGIC_ELF else 'AIVEC'}) for {self.arch_info.name} "
            f"({self.arch_info.coupling}) -- AARF is the default for a part with a separate VectorCore")
    bin = rtDevBinary_t(magic=magic, version=0, data=ctypes.cast(buf, ctypes.c_void_p), length=len(lib))
    handle, stubbuf = ctypes.c_void_p(), ctypes.create_string_buffer(8)  # a stable unique address per function
    info = ctypes.create_string_buffer(name.encode(), len(name)+1)       # kernelInfoExt, the runtime keeps the pointer
    if any(k[0] == name for k in self.binaries) and "dupe" not in self.warned:
      self.warned.add("dupe")
      print(f"ASCEND: {name} is registered twice with different code -- tinygrad names kernels by shape, "
            f"so this is expected; each ELF keeps its own stub")
    rt("rtDevBinaryRegister", ctypes.byref(bin), ctypes.byref(handle))
    rt("rtFunctionRegister", handle, ctypes.cast(stubbuf, ctypes.c_void_p), name.encode(), ctypes.cast(info, ctypes.c_void_p), ctypes.c_uint32(0))
    self._keep += [buf, stubbuf, info, handle]
    self.binaries[key] = stub = ctypes.cast(stubbuf, ctypes.c_void_p).value
    return stub

  def grid_cap(self) -> int|None:
    """The most blocks one launch should carry; None (the default) launches tinygrad's grid as it is.

    `A_GRID=n` pins n, `A_GRID=0` means one block per vector core. The clamp only pays off together with
    the kernel-side stride loop, and that loop does not iterate on a 310B1 (see cce_arch.grid_override),
    so the default stays at "one launch per tinygrad block" until a loop is proven on silicon.
    """
    if (v:=cce_arch.grid_override()) is None: return None
    return v or self.arch_info.max_blocks

  def check_grid(self, blocks:int, launched:int|None=None) -> None:
    """Talk about the grid we did not choose: tinygrad picks the block count from the shape (a fixed
    128-element block budget in codegen/opt/heuristic.py), so on a part with many vector cores a small
    tensor under-fills them, and a huge one runs in many waves of tiny 512B blocks.

    `blocks` is what tinygrad asked for, `launched` what the clamp let through (see grid_cap)."""
    cap = self.arch_info.max_blocks
    if cap is None or "grid" in self.warned: return
    if cap == 1:
      # a single-core part (310B1/dav-m300 is 1 AIC + 1 AIV): every block runs on that one core. The kernel
      # walks the grid itself now, so this is one launch -- but still 512B of work per tinygrad block.
      self.warned.add("grid")
      print(f"ASCEND: {self.arch_info.name} has a single vector core: {blocks} tinygrad blocks "
            f"({blocks * 512}B) run in one launch on it, walked in 512B steps. Per-block work is tinygrad's "
            f"128 elements (see ARCHS.md)")
      return
    if blocks <= cap // 4:
      self.warned.add("grid")
      print(f"ASCEND: {blocks} blocks on {self.arch_info.name}, which has {cap} vector cores -- "
            f"{100*blocks//cap}% occupancy. The block count comes from tinygrad's optimizer, not from here")
      return
    if blocks <= cap: return
    self.warned.add("grid")
    print(f"ASCEND: {blocks} blocks for {cap} vector cores on {self.arch_info.name} "
          f"({self.arch_info.coupling}, {self.arch_info.aiv_per_aic} AIV/AIC) -- the excess runs in "
          f"waves; a grid sized for AI cores leaves half the vector units idle")

  def synchronize(self, timeout:int|None=None):
    if not self.mock: rt("rtStreamSynchronize", ctypes.c_void_p(self.stream))
