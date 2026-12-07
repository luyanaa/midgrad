import pathlib
import shutil
import subprocess
import tempfile
import unittest

from tinygrad.codegen import to_program
from tinygrad.dtype import dtypes
from tinygrad.helpers import getenv, Target
from tinygrad.uop.ops import KernelInfo, UOp
from tinygrad.runtime.ops_dsp import DSPLLVMCompiler, DSPLLVMRenderer


def hexagon_clang(path: str) -> bool:
  if shutil.which(path) is None:
    return False
  try:
    out = subprocess.run([path, "--print-targets"], capture_output=True, text=True, check=True).stdout
  except Exception:
    return False
  return "hexagon" in out.lower()


def elf_info(data: bytes) -> dict[str, int]:
  assert data[:4] == b"\x7fELF"
  assert data[4] == 1, "expected ELF32"
  return {
    "type": int.from_bytes(data[16:18], "little"),
    "machine": int.from_bytes(data[18:20], "little"),
    "flags": int.from_bytes(data[36:40], "little"),
  }


def make_ir() -> str:
  a, b, c = [UOp.param(i, dtypes.int32, (4,)) for i in range(3)]
  i = UOp.range(4, 0)
  sink = c[i].store(a[i] + b[i]).end(i).sink(arg=KernelInfo(name="dsp_add", opts_to_apply=()))
  return to_program(sink, DSPLLVMRenderer(Target("DSP"))).src[2].arg


class TestDSPLLVMCompiler(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    try:
      cls.compiler = DSPLLVMCompiler()
    except Exception as e:
      raise unittest.SkipTest(f"LLVM Hexagon target unavailable: {e}")
    cls.ir = make_ir()

  def test_object_is_hexagon_elf32(self):
    obj = self.compiler.compile_object(self.ir)
    info = elf_info(obj)
    self.assertEqual(info["type"], 1)      # ET_REL
    self.assertEqual(info["machine"], 164) # EM_HEXAGON
    self.assertEqual(info["flags"] & 0x65, 0x65)

  def test_vector_object_disassembles(self):
    objdump = shutil.which("llvm-objdump")
    if objdump is None:
      brew_objdump = pathlib.Path("/opt/homebrew/opt/llvm/bin/llvm-objdump")
      objdump = str(brew_objdump) if brew_objdump.exists() else None
    if objdump is None:
      self.skipTest("llvm-objdump not available")
    ir = """
target triple = "hexagon-unknown-elf"
define void @vadd(i8* noalias %a, i8* noalias %b) #0 {
  %v = load <128 x i8>, i8* %a, align 128
  %w = add <128 x i8> %v, %v
  store <128 x i8> %w, i8* %b, align 128
  ret void
}
attributes #0 = { nounwind "no-builtins" }
"""
    obj = self.compiler.compile_object(ir)
    with tempfile.TemporaryDirectory() as tmp:
      path = pathlib.Path(tmp) / "vadd.o"
      path.write_bytes(obj)
      out = subprocess.run([objdump, "-d", str(path)], capture_output=True, text=True, check=True).stdout
    self.assertIn("vmem", out)
    self.assertIn("vadd", out)

  def test_remote_arg_layout_is_32_bit(self):
    cc = getenv("CC", "clang")
    if not hexagon_clang(cc):
      self.skipTest(f"no Hexagon clang: CC={cc!r}")
    source = """
typedef union { struct { void *pv; unsigned int len; } buf; struct { int fd; unsigned int offset; } dma; } remote_arg;
_Static_assert(sizeof(void*) == 4, "remote_arg must be 32-bit");
_Static_assert(sizeof(remote_arg) == 8, "remote_arg must be 8 bytes");
"""
    with tempfile.TemporaryDirectory() as tmp:
      path = pathlib.Path(tmp) / "abi.c"
      path.write_text(source)
      subprocess.run([cc, "--target=hexagon", "-mcpu=hexagonv65", "-mhvx=v65", "-mhvx-length=128b",
                      "-ffreestanding", "-nostdlib", "-c", str(path), "-o", str(path.with_suffix(".o"))],
                     check=True, capture_output=True)

  def test_compile_returns_shared_object(self):
    ld = getenv("LD", "ld.lld")
    if shutil.which(ld) is None:
      self.skipTest(f"no {ld}")
    so = self.compiler.compile(self.ir)
    info = elf_info(so)
    self.assertEqual(info["type"], 3)      # ET_DYN
    self.assertEqual(info["machine"], 164) # EM_HEXAGON
    self.assertEqual(info["flags"] & 0x65, 0x65)

  def test_link_with_entry_shim(self):
    cc, ld = getenv("CC", "clang"), getenv("LD", "ld.lld")
    if not hexagon_clang(cc) or shutil.which(ld) is None:
      self.skipTest(f"no Hexagon clang/ld.lld: CC={cc!r} LD={ld!r}")
    kernel_ir = """
define void @dsp_add(i32* %a, i32* %b, i32* %c) #0 {
  ret void
}
attributes #0 = { nounwind "no-builtins" }
"""
    entry = """
typedef union { struct { void *pv; unsigned int len; } buf; struct { int fd; unsigned int offset; } dma; } remote_arg;
void dsp_add(void*, void*, void*);
int entry(unsigned long long handle, unsigned int sc, remote_arg* pra) { (void)handle; (void)sc; (void)pra; return 0; }
"""
    so = self.compiler.link(self.compiler.compile_object(kernel_ir), entry)
    info = elf_info(so)
    self.assertEqual(info["type"], 3)      # ET_DYN
    self.assertEqual(info["machine"], 164) # EM_HEXAGON
    self.assertEqual(info["flags"] & 0x65, 0x65)


if __name__ == "__main__":
  unittest.main()
