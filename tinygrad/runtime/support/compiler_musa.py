from __future__ import annotations
import ctypes, functools
from tinygrad.helpers import getenv
from tinygrad.renderer import Compiler, CompileError

MUSA_HOME = getenv("MUSA_HOME", "/usr/local/musa")

@functools.cache
def _mtrtc():
  candidates = [getenv("MTRTC_PATH", ""), f"{MUSA_HOME}/lib/libmtrtc.so", "libmtrtc.so"]
  for path in candidates:
    if not path: continue
    try: return ctypes.CDLL(path)
    except OSError: pass
  raise RuntimeError(f"failed to load libmtrtc, set MTRTC_PATH or MUSA_HOME (tried {candidates})")

def _check(rc:int, prog:ctypes.c_void_p|None=None):
  if rc == 0: return
  err_log = ""
  if prog is not None:
    lib = _mtrtc()
    size = ctypes.c_size_t()
    if lib.mtrtcGetProgramLogSize(prog, ctypes.byref(size)) == 0 and size.value:
      buf = ctypes.create_string_buffer(size.value)
      if lib.mtrtcGetProgramLog(prog, buf) == 0: err_log = buf.value.decode(errors="replace")
  raise CompileError(f"MTRTC Error {rc}: {err_log}")

def _get_bytes(prog:ctypes.c_void_p, get_size, get_data) -> bytes:
  size = ctypes.c_size_t()
  _check(get_size(prog, ctypes.byref(size)), prog)
  buf = ctypes.create_string_buffer(size.value)
  _check(get_data(prog, buf), prog)
  return buf.raw

class MTRTCCompiler(Compiler):
  """MUSA runtime compiler. This is the nvrtc equivalent for mtgpu (mtrtcGetFatBin is nvrtcGetCUBIN)."""
  def __init__(self, arch:str, cache_key:str="musa"):
    self.arch = arch
    self.compile_options = [f"--gpu-architecture={arch}", f"-I{MUSA_HOME}/include", "-I/usr/include", "-I/usr/local/include"]
    super().__init__(f"compile_mtrtc_{cache_key}_{self.arch}")

  def compile(self, src:str) -> bytes:
    lib = _mtrtc()
    lib.mtrtcCreateProgram.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p, ctypes.c_char_p,
                                       ctypes.c_int, ctypes.POINTER(ctypes.c_char_p), ctypes.POINTER(ctypes.c_char_p)]
    lib.mtrtcCreateProgram.restype = ctypes.c_int
    lib.mtrtcCompileProgram.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
    lib.mtrtcCompileProgram.restype = ctypes.c_int
    lib.mtrtcGetFatBinSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
    lib.mtrtcGetFatBinSize.restype = ctypes.c_int
    lib.mtrtcGetFatBin.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.mtrtcGetFatBin.restype = ctypes.c_int
    lib.mtrtcDestroyProgram.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    lib.mtrtcDestroyProgram.restype = ctypes.c_int
    lib.mtrtcGetProgramLogSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
    lib.mtrtcGetProgramLogSize.restype = ctypes.c_int
    lib.mtrtcGetProgramLog.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.mtrtcGetProgramLog.restype = ctypes.c_int

    prog = ctypes.c_void_p()
    _check(lib.mtrtcCreateProgram(ctypes.byref(prog), src.encode(), b"<tinygrad>", 0, None, None))
    try:
      opts = (ctypes.c_char_p * len(self.compile_options))(*[o.encode() for o in self.compile_options])
      _check(lib.mtrtcCompileProgram(prog, len(self.compile_options), opts), prog)
      return _get_bytes(prog, lib.mtrtcGetFatBinSize, lib.mtrtcGetFatBin)
    finally:
      lib.mtrtcDestroyProgram(ctypes.byref(prog))

  def disassemble(self, lib:bytes):
    if getenv("MUSA_DISASM", 0):
      print(f"mtrtc produced {len(lib)} bytes of mtgpu fatbin")
