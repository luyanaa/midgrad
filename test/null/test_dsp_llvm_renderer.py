import ctypes
import os
import shutil
import struct
import subprocess
import unittest

from tinygrad import Context
from tinygrad.codegen import to_program
from tinygrad.device import Buffer, BufferSpec, renderer_name, select_renderer
from tinygrad.dtype import AddrSpace, dtypes
from tinygrad.helpers import getenv, Target
from tinygrad.renderer import TinyELF
from tinygrad.uop.ops import KernelInfo, Ops, UOp
from tinygrad.runtime.ops_dsp import DSPBuffer, DSPDevice, DSPLLVMRenderer, MockDSPProgram


def verify_llvm_ir(src: str) -> None:
  from tinygrad.runtime.autogen import llvm
  ctx = llvm.LLVMContextCreate()
  data = src.encode()
  buf = llvm.LLVMCreateMemoryBufferWithMemoryRangeCopy(ctypes.create_string_buffer(data), len(data), b"src")
  mod, err = llvm.LLVMModuleRef(), ctypes.pointer(ctypes.pointer(ctypes.c_char()))
  try:
    if llvm.LLVMParseIRInContext(ctx, buf, ctypes.pointer(mod), err):
      raise AssertionError(ctypes.string_at(err.contents).decode() if err.contents else "LLVM parse failed")
    if llvm.LLVMVerifyModule(mod, llvm.LLVMReturnStatusAction, err):
      raise AssertionError(ctypes.string_at(err.contents).decode() if err.contents else "LLVM verify failed")
  finally:
    llvm.LLVMDisposeModule(mod)
    llvm.LLVMContextDispose(ctx)


class TestDSPLLVMRenderer(unittest.TestCase):
  def test_capabilities(self):
    self.assertEqual(DSPLLVMRenderer.vector_bytes, 128)
    self.assertTrue(DSPLLVMRenderer.vector_alu)
    self.assertEqual(DSPLLVMRenderer.vector_dtypes, dtypes.ints + (dtypes.bool,))
    self.assertEqual(DSPLLVMRenderer.overread, 512)

  def test_renderer_name(self):
    self.assertEqual(renderer_name(DSPLLVMRenderer, "DSP"), "LLVM")

  def test_allocator_overread_padding(self):
    os.environ["MOCKDSP"] = "1"
    getenv.cache_clear()
    try:
      with Context(DEV="DSP:LLVM"):
        b = Buffer("DSP", 64, options=BufferSpec(cpu_access=True))
        d = b.get_buf("DSP")
        self.assertEqual(d.size, 64)
        self.assertEqual(d.offset, 512)
        self.assertEqual(d.alloc_size, 64 + 2*512)
        self.assertEqual(d.base_va_addr, d.va_addr - 512)
    finally:
      os.environ.pop("MOCKDSP", None)
      getenv.cache_clear()

  def test_select_dsp_llvm(self):
    try:
      ren = select_renderer(Target("DSP", "LLVM"))
    except Exception as e:
      self.skipTest(f"DSP:LLVM unavailable: {e}")
    self.assertIsInstance(ren, DSPLLVMRenderer)

  def test_render_add(self):
    if shutil.which(getenv("LD", "ld.lld")) is None:
      self.skipTest("no ld.lld for DSPLLVMCompiler")
    a, b, c = [UOp.param(i, dtypes.int32, (4,)) for i in range(3)]
    i = UOp.range(4, 0)
    sink = c[i].store(a[i] + b[i]).end(i).sink(arg=KernelInfo(name="dsp_add", opts_to_apply=()))
    prg = to_program(sink, DSPLLVMRenderer(Target("DSP")))
    src = prg.src[2].arg
    self.assertIn("define void @dsp_add", src)
    self.assertIn("define i32 @entry", src)
    self.assertIn("%dcvs_v2_req", src)
    self.assertIn("HAP_power_set", src)
    self.assertIn("getelementptr", src)
    self.assertIn("load i32", src)
    self.assertIn("store i32", src)
    self.assertIn("add i32", src)
    verify_llvm_ir(src)

  def test_device_registers_llvm(self):
    self.assertIn(DSPLLVMRenderer, DSPDevice.renderers)

  def test_mock_renderer_static_elf(self):
    cc, ld = getenv("CC", "clang"), getenv("LD", "ld.lld")
    if shutil.which(cc) is None or shutil.which(ld) is None:
      self.skipTest(f"no {cc}/{ld}")
    try:
      targets = subprocess.run([cc, "--print-targets"], capture_output=True, text=True, check=True).stdout
    except Exception:
      self.skipTest(f"{cc} cannot list targets")
    if "hexagon" not in targets.lower():
      self.skipTest(f"{cc} has no Hexagon backend")
    a, b, c = [UOp.param(i, dtypes.int32, (4,)) for i in range(3)]
    i = UOp.range(4, 0)
    sink = c[i].store(a[i] + b[i]).end(i).sink(arg=KernelInfo(name="dsp_mock", opts_to_apply=()))
    prg = to_program(sink, DSPLLVMRenderer(Target("DSP"), mock=True))
    src = prg.src[2].arg
    self.assertIn("define void @_start", src)
    self.assertIn("inscount", src)
    self.assertIn("mmap2", src)
    self.assertIn("call i32 @exit", src)
    verify_llvm_ir(src)
    elf = TinyELF.from_program(prg)
    self.assertEqual(int.from_bytes(elf.lib[16:18], "little"), 2)  # ET_EXEC
    self.assertEqual(int.from_bytes(elf.lib[18:20], "little"), 164)
    self.assertEqual(int.from_bytes(elf.lib[36:40], "little") & 0x65, 0x65)

  def test_hexagon_intrinsic(self):
    cc, ld = getenv("CC", "clang"), getenv("LD", "ld.lld")
    if shutil.which(cc) is None or shutil.which(ld) is None:
      self.skipTest(f"no {cc}/{ld}")
    try:
      targets = subprocess.run([cc, "--print-targets"], capture_output=True, text=True, check=True).stdout
    except Exception:
      self.skipTest(f"{cc} cannot list targets")
    if "hexagon" not in targets.lower():
      self.skipTest(f"{cc} has no Hexagon backend")
    a = UOp.param(0, dtypes.int32, (4,))
    v = UOp.native("llvm.hexagon.V6.vd0.128B", dtype=dtypes.int32, shape=(32,)).call()
    sink = UOp.sink(a, v, arg=KernelInfo(name="dsp_intrinsic", opts_to_apply=()))
    prg = to_program(sink, DSPLLVMRenderer(Target("DSP"), mock=True))
    src = prg.src[2].arg
    self.assertIn("call <32 x i32> @llvm.hexagon.V6.vd0.128B()", src)
    self.assertIn("declare <32 x i32> @llvm.hexagon.V6.vd0.128B()", src)
    verify_llvm_ir(src)
    elf = TinyELF.from_program(prg)
    self.assertEqual(int.from_bytes(elf.lib[16:18], "little"), 2)  # ET_EXEC

  def test_hexagon_vrmpy_l2fetch(self):
    cc, ld = getenv("CC", "clang"), getenv("LD", "ld.lld")
    if shutil.which(cc) is None or shutil.which(ld) is None:
      self.skipTest(f"no {cc}/{ld}")
    try:
      targets = subprocess.run([cc, "--print-targets"], capture_output=True, text=True, check=True).stdout
    except Exception:
      self.skipTest(f"{cc} cannot list targets")
    if "hexagon" not in targets.lower():
      self.skipTest(f"{cc} has no Hexagon backend")
    acc = UOp.param(0, dtypes.int32, (32,), addrspace=AddrSpace.ALU)
    a = UOp.param(1, dtypes.int32, (32,), addrspace=AddrSpace.ALU)
    b = UOp.param(2, dtypes.int32, (), addrspace=AddrSpace.ALU)
    buf = UOp.param(3, dtypes.int32, (4,), addrspace=AddrSpace.GLOBAL)
    ren = DSPLLVMRenderer(Target("DSP"), mock=True)
    sink = UOp.sink(buf, ren.vrmpybus(acc, a, b), ren.l2fetch(buf, 16), arg=KernelInfo(name="dsp_vrmpy", opts_to_apply=()))
    prg = to_program(sink, ren)
    src = prg.src[2].arg
    self.assertIn("<32 x i32> %data0", src)
    self.assertIn("call <32 x i32> @llvm.hexagon.V6.vrmpybus.acc.128B", src)
    self.assertIn("declare <32 x i32> @llvm.hexagon.V6.vrmpybus.acc.128B(<32 x i32>, <32 x i32>, i32)", src)
    self.assertIn("call void @llvm.hexagon.Y5.l2fetch", src)
    self.assertIn("declare void @llvm.hexagon.Y5.l2fetch(i32*, i64)", src)
    verify_llvm_ir(src)
    elf = TinyELF.from_program(prg)
    self.assertEqual(int.from_bytes(elf.lib[16:18], "little"), 2)  # ET_EXEC

  def test_auto_prefetch(self):
    cc, ld = getenv("CC", "clang"), getenv("LD", "ld.lld")
    if shutil.which(cc) is None or shutil.which(ld) is None:
      self.skipTest(f"no {cc}/{ld}")
    try:
      targets = subprocess.run([cc, "--print-targets"], capture_output=True, text=True, check=True).stdout
    except Exception:
      self.skipTest(f"{cc} cannot list targets")
    if "hexagon" not in targets.lower():
      self.skipTest(f"{cc} has no Hexagon backend")
    a, b, c = [UOp.param(i, dtypes.int32, (4,), addrspace=AddrSpace.GLOBAL) for i in range(3)]
    i = UOp.range(4, 0)
    sink = c[i].store(a[i] + b[i]).end(i).sink(arg=KernelInfo(name="dsp_prefetch", opts_to_apply=()))
    prg = to_program(sink, DSPLLVMRenderer(Target("DSP"), mock=True))
    src = prg.src[2].arg
    self.assertEqual(src.count("call void @llvm.hexagon.Y5.l2fetch"), 3)
    verify_llvm_ir(src)
    elf = TinyELF.from_program(prg)
    self.assertEqual(int.from_bytes(elf.lib[16:18], "little"), 2)  # ET_EXEC

  def test_wmma_int8_dot4(self):
    cc, ld = getenv("CC", "clang"), getenv("LD", "ld.lld")
    if shutil.which(cc) is None or shutil.which(ld) is None:
      self.skipTest(f"no {cc}/{ld}")
    try:
      targets = subprocess.run([cc, "--print-targets"], capture_output=True, text=True, check=True).stdout
    except Exception:
      self.skipTest(f"{cc} cannot list targets")
    if "hexagon" not in targets.lower():
      self.skipTest(f"{cc} has no Hexagon backend")
    ga = UOp.param(0, dtypes.int8, (128,), addrspace=AddrSpace.GLOBAL)
    gb = UOp.param(1, dtypes.int8, (4,), addrspace=AddrSpace.GLOBAL)
    gc = UOp.param(2, dtypes.int32, (32,), addrspace=AddrSpace.GLOBAL)
    a = UOp.stack(*[ga[UOp.const(i, dtypes.int32)] for i in range(128)])
    b = UOp.stack(*[gb[UOp.const(i, dtypes.int32)] for i in range(4)])
    c = UOp.stack(*[gc[UOp.const(i, dtypes.int32)] for i in range(32)])
    wmma = UOp.wmma(a, b, c, (1, 32, 4), 1)
    sink = UOp.sink(wmma, arg=KernelInfo(name="dsp_wmma", opts_to_apply=()))
    prg = to_program(sink, DSPLLVMRenderer(Target("DSP"), mock=True))
    src = prg.src[2].arg
    self.assertIn("shufflevector <4 x i8>", src)
    self.assertIn("call <32 x i32> @llvm.hexagon.V6.vrmpybv.acc.128B", src)
    self.assertIn("declare <32 x i32> @llvm.hexagon.V6.vrmpybv.acc.128B(<32 x i32>, <32 x i32>, <32 x i32>)", src)
    verify_llvm_ir(src)
    elf = TinyELF.from_program(prg)
    self.assertEqual(int.from_bytes(elf.lib[16:18], "little"), 2)  # ET_EXEC

  def test_wmma_int8_dot4_store(self):
    cc, ld = getenv("CC", "clang"), getenv("LD", "ld.lld")
    if shutil.which(cc) is None or shutil.which(ld) is None:
      self.skipTest(f"no {cc}/{ld}")
    try:
      targets = subprocess.run([cc, "--print-targets"], capture_output=True, text=True, check=True).stdout
    except Exception:
      self.skipTest(f"{cc} cannot list targets")
    if "hexagon" not in targets.lower():
      self.skipTest(f"{cc} has no Hexagon backend")
    ga = UOp.param(0, dtypes.int8, (128,), addrspace=AddrSpace.GLOBAL)
    gb = UOp.param(1, dtypes.int8, (4,), addrspace=AddrSpace.GLOBAL)
    gc = UOp.param(2, dtypes.int32, (32,), addrspace=AddrSpace.GLOBAL)
    a = UOp.stack(*[ga[UOp.const(i, dtypes.int32)] for i in range(128)])
    b = UOp.stack(*[gb[UOp.const(i, dtypes.int32)] for i in range(4)])
    c = UOp.stack(*[gc[UOp.const(i, dtypes.int32)] for i in range(32)])
    wmma = UOp.wmma(a, b, c, (1, 32, 4), 1)
    idx = UOp.const(tuple(range(32)), dtypes.int32)
    sink = UOp.sink(UOp(Ops.STORE, src=(gc.index(idx), wmma)), arg=KernelInfo(name="dsp_wmma_store", opts_to_apply=()))
    prg = to_program(sink, DSPLLVMRenderer(Target("DSP"), mock=True))
    src = prg.src[2].arg
    self.assertIn("call <32 x i32> @llvm.hexagon.V6.vrmpybv.acc.128B", src)
    self.assertIn("extractelement <32 x i32>", src)
    self.assertIn("store i32", src)
    verify_llvm_ir(src)
    elf = TinyELF.from_program(prg)
    self.assertEqual(int.from_bytes(elf.lib[16:18], "little"), 2)  # ET_EXEC

  def test_wmma_int8_dot4_qemu(self):
    if shutil.which("qemu-hexagon-static") is None:
      self.skipTest("qemu-hexagon-static not available")
    ga = UOp.param(0, dtypes.int8, (128,), addrspace=AddrSpace.GLOBAL)
    gb = UOp.param(1, dtypes.int8, (4,), addrspace=AddrSpace.GLOBAL)
    gc = UOp.param(2, dtypes.int32, (32,), addrspace=AddrSpace.GLOBAL)
    a = UOp.stack(*[ga[UOp.const(i, dtypes.int32)] for i in range(128)])
    b = UOp.stack(*[gb[UOp.const(i, dtypes.int32)] for i in range(4)])
    c = UOp.stack(*[gc[UOp.const(i, dtypes.int32)] for i in range(32)])
    wmma = UOp.wmma(a, b, c, (1, 32, 4), 1)
    idx = UOp.const(tuple(range(32)), dtypes.int32)
    sink = UOp.sink(UOp(Ops.STORE, src=(gc.index(idx), wmma)), arg=KernelInfo(name="dsp_wmma_qemu", opts_to_apply=()))
    prog = MockDSPProgram(None, TinyELF.from_program(to_program(sink, DSPLLVMRenderer(Target("DSP"), mock=True))))
    av = bytes((i % 7 - 3) & 0xff for i in range(128))
    bv = bytes([0xfe, 3, 0xfc, 5])
    a_buf, b_buf, c_buf = bytearray(av), bytearray(bv), bytearray(128)
    def dsp_buf(data): return DSPBuffer(ctypes.addressof(ctypes.c_char.from_buffer(data)), len(data), None)
    prog(dsp_buf(a_buf), dsp_buf(b_buf), dsp_buf(c_buf))
    sa = [x - 256 if x >= 128 else x for x in av]
    sb = [x - 256 if x >= 128 else x for x in bv]
    expected = [sum(sa[4*i+j] * sb[j] for j in range(4)) for i in range(32)]
    self.assertEqual(list(memoryview(c_buf).cast("i")), expected)

  def test_mock_qemu_execution(self):
    if shutil.which("qemu-hexagon-static") is None:
      self.skipTest("qemu-hexagon-static not available")
    cc, ld = getenv("CC", "clang"), getenv("LD", "ld.lld")
    if shutil.which(cc) is None or shutil.which(ld) is None:
      self.skipTest(f"no {cc}/{ld}")
    a, b, c = [UOp.param(i, dtypes.int32, (4,)) for i in range(3)]
    i = UOp.range(4, 0)
    sink = c[i].store(a[i] + b[i]).end(i).sink(arg=KernelInfo(name="dsp_qemu", opts_to_apply=()))
    prg = to_program(sink, DSPLLVMRenderer(Target("DSP"), mock=True))
    prog = MockDSPProgram(None, TinyELF.from_program(prg))
    data_a, data_b, data_c = bytearray(struct.pack("4i", 1, 2, 3, 4)), bytearray(struct.pack("4i", 10, 20, 30, 40)), bytearray(16)
    def dsp_buf(data): return DSPBuffer(ctypes.addressof(ctypes.c_char.from_buffer(data)), len(data), None)
    prog(dsp_buf(data_a), dsp_buf(data_b), dsp_buf(data_c))
    self.assertEqual(list(memoryview(data_c).cast("i")), [11, 22, 33, 44])

  def test_mock_qemu_large_buffer(self):
    if shutil.which("qemu-hexagon-static") is None:
      self.skipTest("qemu-hexagon-static not available")
    n = 1024
    a, b, c = [UOp.param(i, dtypes.int32, (n,), addrspace=AddrSpace.GLOBAL) for i in range(3)]
    i = UOp.range(n, 0)
    sink = c[i].store(a[i] + b[i]).end(i).sink(arg=KernelInfo(name="dsp_qemu_large", opts_to_apply=()))
    prg = to_program(sink, DSPLLVMRenderer(Target("DSP"), mock=True))
    prog = MockDSPProgram(None, TinyELF.from_program(prg))
    vals = list(range(n))
    data_a, data_b, data_c = bytearray(struct.pack(f"{n}i", *vals)), bytearray(struct.pack(f"{n}i", *([1] * n))), bytearray(4 * n)
    def dsp_buf(data): return DSPBuffer(ctypes.addressof(ctypes.c_char.from_buffer(data)), len(data), None)
    prog(dsp_buf(data_a), dsp_buf(data_b), dsp_buf(data_c))
    self.assertEqual(list(memoryview(data_c).cast("i")), [x + 1 for x in vals])

  def test_mock_qemu_mulhi(self):
    if shutil.which("qemu-hexagon-static") is None:
      self.skipTest("qemu-hexagon-static not available")
    ren = DSPLLVMRenderer(Target("DSP"), mock=True)
    a, b, c = [UOp.param(i, dtypes.int32, (4,)) for i in range(3)]
    i = UOp.range(4, 0)
    sink = c[i].store(ren.mulhi(a[i], b[i])).end(i).sink(arg=KernelInfo(name="dsp_qemu_mulhi", opts_to_apply=()))
    prg = to_program(sink, ren)
    prog = MockDSPProgram(None, TinyELF.from_program(prg))
    av, bv = [0x40000000, 123456789, -123456789, 0x7fffffff], [2, -3, 100, -2]
    data_a, data_b, data_c = bytearray(struct.pack("4i", *av)), bytearray(struct.pack("4i", *bv)), bytearray(16)
    def dsp_buf(data): return DSPBuffer(ctypes.addressof(ctypes.c_char.from_buffer(data)), len(data), None)
    prog(dsp_buf(data_a), dsp_buf(data_b), dsp_buf(data_c))
    self.assertEqual(list(memoryview(data_c).cast("i")), [(x*y) >> 32 for x, y in zip(av, bv)])

  def test_mock_qemu_unsigned_mulhi(self):
    if shutil.which("qemu-hexagon-static") is None:
      self.skipTest("qemu-hexagon-static not available")
    ren = DSPLLVMRenderer(Target("DSP"), mock=True)
    a, b, c = [UOp.param(i, dtypes.uint32, (4,), addrspace=AddrSpace.GLOBAL) for i in range(3)]
    i = UOp.range(4, 0)
    sink = c[i].store(ren.mulhi(a[i], b[i], unsigned=True)).end(i).sink(arg=KernelInfo(name="dsp_qemu_umulhi", opts_to_apply=()))
    prog = MockDSPProgram(None, TinyELF.from_program(to_program(sink, ren)))
    av, bv = [0xffffffff, 0x80000000, 123456789, 0xdeadbeef], [3, 2, 0xffffffff, 0x12345678]
    data_a, data_b, data_c = bytearray(struct.pack("4I", *av)), bytearray(struct.pack("4I", *bv)), bytearray(16)
    def dsp_buf(data): return DSPBuffer(ctypes.addressof(ctypes.c_char.from_buffer(data)), len(data), None)
    prog(dsp_buf(data_a), dsp_buf(data_b), dsp_buf(data_c))
    self.assertEqual(list(memoryview(data_c).cast("I")), [(x*y) >> 32 for x, y in zip(av, bv)])

  def test_render_mixed_args_and_tinyelf(self):
    if shutil.which(getenv("LD", "ld.lld")) is None:
      self.skipTest("no ld.lld for DSPLLVMCompiler")
    a, b, c = [UOp.param(i, dtypes.int32, (4,)) for i in range(3)]
    n = UOp.param(3, dtypes.int32, (), addrspace=AddrSpace.ALU)
    i = UOp.range(4, 0)
    sink = c[i].store(a[i] + b[i] + n).end(i).sink(arg=KernelInfo(name="dsp_mixed", opts_to_apply=()))
    prg = to_program(sink, DSPLLVMRenderer(Target("DSP")))
    src = prg.src[2].arg
    self.assertIn("define void @dsp_mixed", src)
    self.assertIn("i32 %val3", src)
    verify_llvm_ir(src)

    elf = TinyELF.from_program(prg)
    self.assertEqual(elf.lib[:4], b"\x7fELF")
    self.assertEqual(int.from_bytes(elf.lib[16:18], "little"), 3)  # ET_DYN
    self.assertEqual(len(elf.signature), 4)


if __name__ == "__main__":
  unittest.main()
