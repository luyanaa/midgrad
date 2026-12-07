from __future__ import annotations
import ctypes, os, mmap, tempfile, pathlib, array, threading, contextlib, subprocess, struct, hashlib
from tinygrad.device import BufferStorage, MMIOInterface, BufferSpec, Compiled, Allocator, Program
from tinygrad.renderer import Compiler, TinyELF
from tinygrad.dtype import dtypes, AddrSpace
from tinygrad.uop.ops import Ops, PatternMatcher, UOp, UPat
from tinygrad.helpers import getenv, round_up, mv_address, to_mv, cpu_objdump, system, DEBUG, suppress_finalizing, Target, unwrap
from tinygrad.renderer.cstyle import ClangRenderer
from tinygrad.renderer.llvmir import LLVMRenderer, base_rewrite, ldt, lparam
from tinygrad.renderer.tc import dsp_int8_dot4
from tinygrad.runtime.support.compiler_llvm import LLVMCompiler
from tinygrad.runtime.autogen import libc, qcom_dsp
if getenv("IOCTL"): import extra.dsp.run # noqa: F401 # pylint: disable=unused-import

class DSPRenderer(ClangRenderer):
  buffer_suffix = " restrict __attribute__((align_value(128)))"
  kernel_typedef = "__attribute__((noinline)) void"
  packed_args = False
  vector_alu = True
  vector_bytes = 128
  vector_dtypes = dtypes.ints + (dtypes.bool,)
  overread = 512
  type_map = { **ClangRenderer.type_map, dtypes.uint64: "unsigned long long", dtypes.int64: "long long" }
  code_for_op = {k:v for k,v in ClangRenderer.code_for_op.items() if k != Ops.SQRT}

  def __init__(self, target:Target): self.target, self.compiler = target, DSPCompiler()

  def _render_defines(self, uops) -> list[str]:
    return ['''/* DSP boilerplate */ struct dcvs_v2_req { int type; int _pad; _Bool dcvs_enable; char dcvs_option; _Bool set_latency; int latency;
      _Bool set_dcvs_params; short _pad2; char target_corner; char min_corner; char max_corner; int _pad3[3];};''','int HAP_power_set(void*, void*);',
      'typedef union { struct { void *pv; unsigned int len; } buf; struct { int fd; unsigned int offset; } dma; } remote_arg;',
      'void* HAP_mmap(void *addr, int len, int prot, int flags, int fd, long offset);', 'int HAP_munmap(void *addr, int len);',
      'unsigned long long HAP_perf_get_time_us(void);'] + super()._render_defines(uops)

  def _render_entry(self, function_name:str, bufs:list[tuple[str,tuple[UOp,bool]]]) -> str:
    msrc = ['int entry(unsigned long long handle, unsigned int sc, remote_arg* pra) {',
            'struct dcvs_v2_req req = {.type=7, .dcvs_enable=0, .set_latency=1, .latency=100, .set_dcvs_params=1, .target_corner = 6 /* TURBO */};',
            'HAP_power_set((void*)handle, (void*)&req);']
    msrc += ['if ((sc>>24) != 2) return 0;']
    msrc += [f'{self._render_dtype(b[1][0].dtype) if b[1][0].addrspace == AddrSpace.ALU else "int"} sz_or_val_{i} = '
             f'*({self._render_dtype(b[1][0].dtype) if b[1][0].addrspace == AddrSpace.ALU else "int"}*)((char*)pra[0].buf.pv+{i*8});'
             for i,b in enumerate(bufs)]
    gbufs = [i for i,b in enumerate(bufs) if b[1][0].addrspace == AddrSpace.GLOBAL]
    msrc += [f'int off{i} = ((int*)pra[1].buf.pv)[{j}];' for j,i in enumerate(gbufs)]
    msrc += [f'void *buf_{i} = HAP_mmap(0,sz_or_val_{i},3,0,pra[{j+3}].dma.fd,0)+off{i};' for j,i in enumerate(gbufs)]
    msrc += ["unsigned long long start = HAP_perf_get_time_us();"]
    fbufs = [(f'buf_{i}' if b[1][0].addrspace == AddrSpace.GLOBAL else f'sz_or_val_{i}') for i,b in enumerate(bufs)]
    msrc += [f"{function_name}({', '.join(fbufs)});"]
    msrc += ["*(unsigned long long *)(pra[2].buf.pv) = HAP_perf_get_time_us() - start;"]
    msrc += [f'HAP_munmap(buf_{i}, sz_or_val_{i});' for i,b in enumerate(bufs) if b[1][0].addrspace == AddrSpace.GLOBAL]
    msrc += ["return 0; }"]
    return '\n'.join(msrc)

  def supported_dtypes(self): return {d for d in super().supported_dtypes() if d not in dtypes.fp8s+(dtypes.bfloat16,)}

def render_wmma_dsp(ctx, wmma:UOp) -> str|None:
  # (N=1, M=32, K=4): one HVX vrmpybv does 32 signed int8 dot4 operations.
  # Qualcomm V73 HVX PRM 80-N2040-54 Rev. AB 6.8: signed*signed, per 32-bit lane.
  # B is replicated per lane so each lane sees the same four bytes.
  if wmma.arg[0] != (1, 32, 4) or wmma.arg[1] is not dtypes.int8: return None
  a, b, c = wmma.src
  if (a.max_numel(), b.max_numel(), c.max_numel()) != (128, 4, 32): return None
  out = ctx[wmma]
  mask = ", ".join(f"i32 {i & 3}" for i in range(128))
  return "\n".join([
    f"  {out}_a = bitcast <128 x i8> {ctx[a]} to <32 x i32>",
    f"  {out}_b0 = shufflevector <4 x i8> {ctx[b]}, <4 x i8> undef, <128 x i32> <{mask}>",
    f"  {out}_b = bitcast <128 x i8> {out}_b0 to <32 x i32>",
    f"  {out} = call <32 x i32> @llvm.hexagon.V6.vrmpybv.acc.128B(<32 x i32> {ctx[c]}, <32 x i32> {out}_a, <32 x i32> {out}_b)",
  ])


class DSPLLVMRenderer(LLVMRenderer):
  """LLVM IR emitter for the DSP. Emits target-neutral IR plus llvm.hexagon.* native declarations."""
  has_local = False
  global_max = (1, 0, 0)
  packed_args = False
  abi = None
  vector_alu = True
  vector_bytes = 128
  vector_dtypes = dtypes.ints + (dtypes.bool,)
  overread = 512
  string_rewrite = base_rewrite

  def __init__(self, target:Target, mock:bool|None=None):
    self.mock = getenv("MOCKDSP") if mock is None else mock
    super().__init__(target)
    self.compiler = DSPLLVMCompiler(mock=self.mock)
    self.tensor_cores = [dsp_int8_dot4]
    self.string_rewrite = base_rewrite + PatternMatcher([
      (UPat(Ops.WMMA, name="wmma"), render_wmma_dsp),
    ])

  @staticmethod
  def vrmpybus(acc:UOp, a:UOp, b:UOp) -> UOp:
    """HVX vrmpybus: 32 packed 32-bit accumulators += unsigned-byte A * signed-byte B."""
    return UOp.native("llvm.hexagon.V6.vrmpybus.acc.128B", dtype=dtypes.int32, shape=(32,)).call(acc, a, b)

  @staticmethod
  def l2fetch(ptr:UOp, size:int) -> UOp:
    """Prefetch a region into L2. ptr must be a pointer-valued UOp."""
    return UOp.native("llvm.hexagon.Y5.l2fetch", dtype=dtypes.void).call(ptr, UOp.const(size, dtypes.int64))

  @staticmethod
  def mulhi(a:UOp, b:UOp, unsigned:bool=False) -> UOp:
    """High 32 bits of a 32x32 multiply."""
    wide, out = (dtypes.uint64, dtypes.uint32) if unsigned else (dtypes.int64, dtypes.int32)
    return ((a.cast(wide) * b.cast(wide)) >> 32).cast(out)

  def render(self, uops:list[UOp]) -> str:
    local_args, body = self._render_kernel(uops)
    prefetch = [self.l2fetch(u, u.max_numel()*u.dtype.itemsize)
                for _, u in self._last_args if u.addrspace is AddrSpace.GLOBAL and u.max_numel() > 0]
    if prefetch:
      # emit before the body so the data is in flight before the first load
      lines = [f"  call void @llvm.hexagon.Y5.l2fetch({ldt(u.dtype, ptr=True)} {name}, i64 {u.max_numel()*u.dtype.itemsize})"
               for name, u in self._last_args if u.addrspace is AddrSpace.GLOBAL and u.max_numel() > 0]
      body = body.replace("{\n", "{\n" + "\n".join(lines) + "\n", 1)
    entry = self._render_mock_entry_ir() if self.mock else self._render_entry_ir()
    return "\n".join((*local_args, body, entry, self._render_footer([*uops, *prefetch])))

  def _render_entry_ir(self) -> str:
    args, name = self._last_args, self._last_name
    lines = [
      "%remote_arg = type { i8*, i32 }",
      "%dcvs_v2_req = type { i32, i32, i8, i8, i8, i32, i8, i16, i8, i8, i8, [3 x i32] }",
      "declare i8* @HAP_mmap(i8*, i32, i32, i32, i32, i32)",
      "declare i32 @HAP_munmap(i8*, i32)",
      "declare i64 @HAP_perf_get_time_us()",
      "declare i32 @HAP_power_set(i8*, i8*)",
      "declare void @llvm.memset.p0.i32(i8*, i8, i32, i1)",
      "define i32 @entry(i64 %handle, i32 %sc, %remote_arg* %pra) {",
      "entry:",
      "  %req = alloca %dcvs_v2_req, align 4",
      "  %req_i8 = bitcast %dcvs_v2_req* %req to i8*",
      "  call void @llvm.memset.p0.i32(i8* %req_i8, i8 0, i32 36, i1 false)",
      "  %req_type = getelementptr %dcvs_v2_req, %dcvs_v2_req* %req, i32 0, i32 0",
      "  store i32 7, i32* %req_type, align 4",
      "  %req_lat_on = getelementptr %dcvs_v2_req, %dcvs_v2_req* %req, i32 0, i32 4",
      "  store i8 1, i8* %req_lat_on, align 1",
      "  %req_lat = getelementptr %dcvs_v2_req, %dcvs_v2_req* %req, i32 0, i32 5",
      "  store i32 100, i32* %req_lat, align 4",
      "  %req_dcvs = getelementptr %dcvs_v2_req, %dcvs_v2_req* %req, i32 0, i32 6",
      "  store i8 1, i8* %req_dcvs, align 1",
      "  %req_corner = getelementptr %dcvs_v2_req, %dcvs_v2_req* %req, i32 0, i32 8",
      "  store i8 6, i8* %req_corner, align 1",
      "  %handle32 = trunc i64 %handle to i32",
      "  %handle_ptr = inttoptr i32 %handle32 to i8*",
      "  %ps = call i32 @HAP_power_set(i8* %handle_ptr, i8* %req_i8)",
      "  %method = lshr i32 %sc, 24",
      "  %is_invoke = icmp eq i32 %method, 2",
      "  br i1 %is_invoke, label %run, label %exit",
      "run:",
      "  %pra0 = getelementptr %remote_arg, %remote_arg* %pra, i32 0, i32 0",
      "  %args_pv = load i8*, i8** %pra0, align 4",
      "  %pra1 = getelementptr %remote_arg, %remote_arg* %pra, i32 1, i32 0",
      "  %offs_pv = load i8*, i8** %pra1, align 4",
      "  %pra2 = getelementptr %remote_arg, %remote_arg* %pra, i32 2, i32 0",
      "  %timer_pv = load i8*, i8** %pra2, align 4",
    ]
    call_args: list[str] = []
    mapped: list[tuple[int, int]] = []  # (arg index, size name)
    gidx = 0
    for i, (_, u) in enumerate(args):
      lines.append(f"  %argp{i} = getelementptr i8, i8* %args_pv, i32 {i*8}")
      if u.addrspace is AddrSpace.GLOBAL:
        lines += [
          f"  %argp_i{i} = bitcast i8* %argp{i} to i32*",
          f"  %size{i} = load i32, i32* %argp_i{i}, align 4",
          f"  %pra_fd{i} = getelementptr %remote_arg, %remote_arg* %pra, i32 {3+gidx}",
          f"  %fdp{i} = bitcast %remote_arg* %pra_fd{i} to i32*",
          f"  %fd{i} = load i32, i32* %fdp{i}, align 4",
          f"  %map{i} = call i8* @HAP_mmap(i8* null, i32 %size{i}, i32 3, i32 0, i32 %fd{i}, i32 0)",
          f"  %offp{i} = getelementptr i8, i8* %offs_pv, i32 {gidx*4}",
          f"  %offp_i{i} = bitcast i8* %offp{i} to i32*",
          f"  %off{i} = load i32, i32* %offp_i{i}, align 4",
          f"  %buf{i} = getelementptr i8, i8* %map{i}, i32 %off{i}",
          f"  %bufcast{i} = bitcast i8* %buf{i} to {ldt(u.dtype, ptr=True)}",
        ]
        call_args.append(f"{ldt(u.dtype, ptr=True)} %bufcast{i}")
        mapped.append((i, i))
        gidx += 1
      else:
        ty = ldt(u.dtype)
        lines += [
          f"  %argp_ty{i} = bitcast i8* %argp{i} to {ty}*",
          f"  %val{i} = load {ty}, {ty}* %argp_ty{i}, align {min(max(u.dtype.itemsize, 1), 8)}",
        ]
        call_args.append(f"{ty} %val{i}")
    lines += [
      "  %start = call i64 @HAP_perf_get_time_us()",
      f"  call void @{name}({', '.join(call_args)})",
      "  %end = call i64 @HAP_perf_get_time_us()",
      "  %dt = sub i64 %end, %start",
      "  %timer_ptr = bitcast i8* %timer_pv to i64*",
      "  store i64 %dt, i64* %timer_ptr, align 8",
    ]
    lines += [f"  %unmap{i} = call i32 @HAP_munmap(i8* %map{i}, i32 %size{i})" for i, _ in mapped]
    lines += ["  ret i32 0", "exit:", "  ret i32 0", "}"]
    return "\n".join(lines)

  def _render_mock_entry_ir(self) -> str:
    args, name = self._last_args, self._last_name
    lines = [
      "declare i32 @read(i32, i8*, i32)",
      "declare i32 @write(i32, i8*, i32)",
      "declare i32 @exit(i32)",
      "declare i8* @mmap2(i8*, i32, i32, i32, i32, i32)",
      "declare i32 @inscount()",
      "define void @_start() {",
      "entry:",
    ]
    call_args: list[str] = []
    for i, (_, u) in enumerate(args):
      if u.addrspace is AddrSpace.GLOBAL:
        size = u.max_numel() * u.dtype.itemsize
        lines += [
          f"  %buf{i} = call i8* @mmap2(i8* null, i32 {size}, i32 3, i32 33, i32 -1, i32 0)",
          f"  %read_off{i} = alloca i32, align 4",
          f"  store i32 0, i32* %read_off{i}, align 4",
          f"  br label %read_loop{i}",
          f"read_loop{i}:",
          f"  %read_off_v{i} = load i32, i32* %read_off{i}, align 4",
          f"  %read_cmp{i} = icmp slt i32 %read_off_v{i}, {size}",
          f"  br i1 %read_cmp{i}, label %read_body{i}, label %read_done{i}",
          f"read_body{i}:",
          f"  %read_ptr{i} = getelementptr i8, i8* %buf{i}, i32 %read_off_v{i}",
          f"  %read_left{i} = sub i32 {size}, %read_off_v{i}",
          f"  %read_n{i} = call i32 @read(i32 0, i8* %read_ptr{i}, i32 %read_left{i})",
          f"  %read_new{i} = add i32 %read_off_v{i}, %read_n{i}",
          f"  store i32 %read_new{i}, i32* %read_off{i}, align 4",
          f"  %read_ok{i} = icmp sgt i32 %read_n{i}, 0",
          f"  br i1 %read_ok{i}, label %read_loop{i}, label %read_done{i}",
          f"read_done{i}:",
          f"  %bufcast{i} = bitcast i8* %buf{i} to {ldt(u.dtype, ptr=True)}",
        ]
        call_args.append(f"{ldt(u.dtype, ptr=True)} %bufcast{i}")
      else:
        ty, align = ldt(u.dtype), min(max(u.dtype.itemsize, 1), 8)
        lines += [
          f"  %valp{i} = alloca {ty}, align {align}",
          f"  %valpi{i} = bitcast {ty}* %valp{i} to i8*",
          f"  %rd{i} = call i32 @read(i32 0, i8* %valpi{i}, i32 {u.dtype.itemsize})",
          f"  %val{i} = load {ty}, {ty}* %valp{i}, align {align}",
        ]
        call_args.append(f"{ty} %val{i}")
    lines += [
      "  %st = call i32 @inscount()",
      f"  call void @{name}({', '.join(call_args)})",
      "  %en = call i32 @inscount()",
      "  %et = sub i32 %en, %st",
      "  %etp = alloca i32, align 4",
      "  store i32 %et, i32* %etp, align 4",
      "  %etpi = bitcast i32* %etp to i8*",
      "  %wet = call i32 @write(i32 1, i8* %etpi, i32 4)",
    ]
    for i, (_, u) in enumerate(args):
      if u.addrspace is AddrSpace.GLOBAL:
        lines.append(f"  %wbuf{i} = call i32 @write(i32 1, i8* %buf{i}, i32 {u.max_numel() * u.dtype.itemsize})")
    lines += ["  %ex = call i32 @exit(i32 0)", "  ret void", "}"]
    return "\n".join(lines)

  def _render_footer(self, uops:list[UOp]) -> str:
    decls = {x.body.arg.code: f"declare {ldt(x.dtype, x.max_numel())} @{x.body.arg.code}({', '.join(map(lparam, x.src[1:]))})"
             for x in uops if x.op is Ops.CALL and x.body.op is Ops.NATIVE}
    if any(x.op is Ops.WMMA and x.arg[0] == (1, 32, 4) and x.arg[1] is dtypes.int8 for x in uops):
      decls["llvm.hexagon.V6.vrmpybv.acc.128B"] = \
        "declare <32 x i32> @llvm.hexagon.V6.vrmpybv.acc.128B(<32 x i32>, <32 x i32>, <32 x i32>)"
    return "\n".join([*decls.values(), 'attributes #0 = { nounwind "no-builtins" }'])

  def supported_dtypes(self): return {d for d in super().supported_dtypes() if d not in dtypes.fp8s+(dtypes.bfloat16,)}

DSP_LLVM_LINK_SECTIONS = ['text', 'rela.plt', 'rela.dyn', 'plt', 'data', 'bss', 'hash', 'dynamic',
                          'got', 'got.plt', 'dynsym', 'dynstr', 'symtab', 'shstrtab', 'strtab']
DSP_LLVM_LINK_SCRIPT = "SECTIONS { . = 0x0; " + \
  "\n".join(f".{n} : ALIGN(4096) {{ *(.{n}) }}" for n in DSP_LLVM_LINK_SECTIONS) + \
  "\n/DISCARD/ : { *(.note .note.* .gnu.hash .comment) } }"

class DSPLLVMCompiler(LLVMCompiler):
  """Compile LLVM IR to a Hexagon object, optionally linking a C entry shim into a shared object."""
  def __init__(self, mock:bool=False):
    self.mock = mock
    key = hashlib.sha256(DSP_LLVM_LINK_SCRIPT.encode()).hexdigest()[:16]
    method = "mock_clang_noeh" if mock else "shared"
    super().__init__("hexagon", "hexagonv65", "+hvx,+hvx-length128b", cache_key=f"compile_dsp_llvm_v65_hvx128_{method}_{key}")

  def disassemble(self, lib:bytes): return cpu_objdump(lib, "llvm-objdump")

  def compile_object(self, src:str) -> bytes:
    return super().compile(src)

  def _link_object(self, kernel_obj:bytes) -> bytes:
    ld = getenv("LD", "ld.lld")
    with tempfile.TemporaryDirectory() as tmp:
      d = pathlib.Path(tmp)
      (d/"kernel.o").write_bytes(kernel_obj)
      (d/"link.ld").write_text(DSP_LLVM_LINK_SCRIPT)
      self._run([ld, "-shared", "-T", str(d/"link.ld"), str(d/"kernel.o"), "-o", str(d/"out.so")])
      return (d/"out.so").read_bytes()

  def _link_static(self, kernel_obj:bytes) -> bytes:
    cc = getenv("CC", "clang")
    with tempfile.TemporaryDirectory() as tmp:
      d = pathlib.Path(tmp)
      (d/"kernel.o").write_bytes(kernel_obj)
      (d/"shim.c").write_text(mockdsp_shim)
      self._run([cc, "--target=hexagon", "-mcpu=hexagonv65", "-mhvx=v65", "-mhvx-length=128b",
                 "-ffreestanding", "-nostdlib", "-fno-stack-protector", "-c", str(d/"shim.c"), "-o", str(d/"shim.o")])
      self._run([cc, "--target=hexagon", "-mcpu=hexagonv65", "-mhvx=v65", "-mhvx-length=128b",
                 "-static", "-nostdlib", "-fuse-ld=lld", "-Wl,--no-eh-frame-hdr",
                 str(d/"shim.o"), str(d/"kernel.o"), "-o", str(d/"out")])
      return (d/"out").read_bytes()

  def compile(self, src:str) -> bytes:
    obj = self.compile_object(src)
    return self._link_static(obj) if self.mock else self._link_object(obj)

  @staticmethod
  def _run(cmd:list[str]) -> None:
    try:
      subprocess.run(cmd, check=True, capture_output=True)
    except FileNotFoundError as e:
      raise RuntimeError(f"{cmd[0]} not found; set CC/LD for the Hexagon toolchain") from e
    except subprocess.CalledProcessError as e:
      raise RuntimeError(f"{cmd[0]} failed:\n{e.stderr.decode(errors='replace')}") from e

  def link(self, kernel_obj:bytes, entry_src:str) -> bytes:
    cc, ld = getenv("CC", "clang"), getenv("LD", "ld.lld")
    with tempfile.TemporaryDirectory() as tmp:
      d = pathlib.Path(tmp)
      (d/"kernel.o").write_bytes(kernel_obj)
      (d/"entry.c").write_text(entry_src)
      (d/"link.ld").write_text(DSP_LLVM_LINK_SCRIPT)
      self._run([cc, "--target=hexagon", "-mcpu=hexagonv65", "-mhvx=v65", "-mhvx-length=128b",
                 "-fPIC", "-ffreestanding", "-nostdlib", "-c", str(d/"entry.c"), "-o", str(d/"entry.o")])
      self._run([ld, "-shared", "-T", str(d/"link.ld"), str(d/"entry.o"), str(d/"kernel.o"), "-o", str(d/"out.so")])
      return (d/"out.so").read_bytes()

def rpc_sc(method=0, ins=0, outs=0, fds=0): return (method << 24) | (ins << 16) | (outs << 8) | fds
def rpc_prep_args(ins=None, outs=None, in_fds=None):
  ins, outs, in_fds = ins or list(), outs or list(), in_fds or list()

  pra = (qcom_dsp.union_remote_arg * (len(ins) + len(outs) + len(in_fds)))()
  fds = (ctypes.c_int32 * (len(ins) + len(outs) + len(in_fds)))(*([-1] * (len(ins) + len(outs))), *in_fds)
  attrs = (ctypes.c_uint32 * (len(ins) + len(outs) + len(in_fds)))(*([0] * (len(ins) + len(outs))), *([1] * (len(in_fds))))

  for i, mv in enumerate(ins + outs): pra[i].buf.pv, pra[i].buf.len = ctypes.c_void_p(mv_address(mv) if mv.nbytes > 0 else 0), mv.nbytes
  return pra, fds, attrs, (ins, outs)

class DSPProgram(Program['DSPDevice']):
  def __init__(self, dev:DSPDevice, obj:TinyELF, links=None): self.dev, self.lib, self.signature = dev, obj.lib, obj.signature

  def __call__(self, *args, global_size:tuple[int,int,int]=(1,1,1), local_size:tuple[int,int,int]=(1,1,1), wait=False, **kw):
    bufs = [b for b,(_,a,_,_) in zip(args, self.signature) if a is not AddrSpace.ALU]
    if len(bufs) >= 16: raise RuntimeError(f"Too many buffers to execute: {len(bufs)}")

    pra, fds, attrs, _ = rpc_prep_args(ins=[var_vals_mv:=memoryview(bytearray(len(args)*8)), off_mv:=memoryview(bytearray(len(bufs)*4))],
                                       outs=[timer:=memoryview(bytearray(8)).cast('Q')], in_fds=[b.share_info.fd for b in bufs])
    for i,(b,(_,a,dt,_)) in enumerate(zip(args, self.signature)):
      struct.pack_into(unwrap(dt.fmt) if a is AddrSpace.ALU else 'i', var_vals_mv, i*8, b if a is AddrSpace.ALU else b.size)
    off_mv.cast('I')[:] = array.array('I', tuple(b.offset for b in bufs))
    self.dev.exec_lib(self.lib, rpc_sc(method=2, ins=2, outs=1, fds=len(bufs)), pra, fds, attrs)
    return timer[0] / 1e6

class DSPBuffer:
  def __init__(self, va_addr:int, size:int, share_info, offset:int=0, base_va_addr:int|None=None, alloc_size:int|None=None):
    self.va_addr, self.size, self.share_info, self.offset = va_addr, size, share_info, offset
    self.base_va_addr = va_addr if base_va_addr is None else base_va_addr
    self.alloc_size = size if alloc_size is None else alloc_size

class DSPAllocator(Allocator['DSPDevice']):
  def _alloc(self, size:int, options:BufferSpec) -> BufferStorage:
    pad, alloc_size = getattr(self.dev, "overread", 0), size + 2*getattr(self.dev, "overread", 0)
    if getattr(self.dev, "mock", False): fd, share_info, flags = -1, None, mmap.MAP_SHARED|mmap.MAP_ANONYMOUS
    else:
      b = qcom_dsp.ION_IOC_ALLOC(self.dev.ion_fd, len=alloc_size, align=0x200, heap_id_mask=1<<qcom_dsp.ION_SYSTEM_HEAP_ID, flags=qcom_dsp.ION_FLAG_CACHED)
      fd, flags = (share_info:=qcom_dsp.ION_IOC_SHARE(self.dev.ion_fd, handle=b.handle)).fd, mmap.MAP_SHARED
    base = libc.mmap(0, alloc_size, mmap.PROT_READ|mmap.PROT_WRITE, flags, fd, 0)
    opaque = DSPBuffer(base+pad, size, share_info, offset=pad, base_va_addr=base, alloc_size=alloc_size)
    return BufferStorage(opaque, opaque.share_info, MMIOInterface(opaque.va_addr, size))

  @suppress_finalizing
  def _free(self, storage:BufferStorage, options:BufferSpec):
    libc.munmap(storage.buf.base_va_addr, storage.buf.alloc_size)
    if storage.buf.share_info is not None:
      os.close(storage.buf.share_info.fd)
      qcom_dsp.ION_IOC_FREE(self.dev.ion_fd, handle=storage.buf.share_info.handle)

  def _as_buffer(self, src:DSPBuffer) -> memoryview: return to_mv(src.va_addr, src.size)
  def _copyin(self, dest:DSPBuffer, src:memoryview): ctypes.memmove(dest.va_addr, mv_address(src), src.nbytes)
  def _copyout(self, dest:memoryview, src:DSPBuffer): ctypes.memmove(mv_address(dest), src.va_addr, dest.nbytes)
  def _offset(self, buf, size:int, offset:int) -> DSPBuffer:
    return DSPBuffer(buf.va_addr+offset, size, buf.share_info, buf.offset+offset, buf.base_va_addr, buf.alloc_size)

class DSPCompiler(Compiler):
  def __init__(self, mock:bool=False):
    self.mock, compiler_args = mock, "--target=hexagon -mcpu=hexagonv65 -fuse-ld=lld -nostdlib -mhvx=v65 -mhvx-length=128b"
    if mock: self.args = f"-static {compiler_args}"
    else:
      # Generate link script to pass into clang. Aligning all used sections to 4k fixes invoke problem.
      sections = ['text', 'rela.plt', 'rela.dyn', 'plt', 'data', 'bss', 'hash', 'dynamic',
                  'got', 'got.plt', 'dynsym', 'dynstr', 'symtab', 'shstrtab', 'strtab']
      sections_link = '\n'.join([f'.{n} : ALIGN(4096) {{ *(.{n}) }}' for n in sections])
      with tempfile.NamedTemporaryFile(delete=False) as self.link_ld:
        self.link_ld.write(f"SECTIONS {{ . = 0x0; {sections_link}\n /DISCARD/ : {{ *(.note .note.* .gnu.hash .comment) }} }}".encode())
        self.link_ld.flush()

      self.args = f"-shared {compiler_args} -T{self.link_ld.name}"

    super().__init__(None if mock else "compile_dsp")

  def __del__(self):
    if not self.mock: os.unlink(self.link_ld.name)

  def compile(self, src:str) -> bytes:
    # TODO: remove file write. sadly clang doesn't like the use of /dev/stdout here
    with tempfile.NamedTemporaryFile(delete=True) as f:
      system(f"{getenv('CC','clang')} {self.args} -O2 -Wall -Werror -fno-stack-protector -x c -fPIC " +
             f"-ffreestanding -nostdlib - -o {f.name}", input=src.encode())
      return pathlib.Path(f.name).read_bytes()

  def disassemble(self, lib:bytes): return cpu_objdump(lib, "llvm-objdump")


class MockDSPRenderer(DSPRenderer):
  def __init__(self, target:Target): self.target, self.compiler = target, DSPCompiler(mock=True)
  def _render_defines(self, uops) -> list[str]: return ClangRenderer._render_defines(self, uops)
  def _render_entry(self, function_name:str, bufs:list[tuple[str,tuple[UOp,bool]]]) -> str:
    # https://gpages.juszkiewicz.com.pl/syscalls-table/syscalls.html
    # control register 21 is HEX_REG_QEMU_INSN_CNT, 0x6a15c000 loads it
    msrc = [mockdsp_boilerplate, 'void _start(void) {']
    for i,b in enumerate(bufs):
      if b[1][0].addrspace == AddrSpace.GLOBAL:
        sz = b[1][0].max_numel()*b[1][0].dtype.itemsize
        # for loop for big reads
        msrc.append(f"void *buf{i} = mmap2(0, {sz}, 3, 0x21, -1, 0); for(int rd = 0; rd < {sz}; rd += read(0, buf{i}+rd, {sz}-rd));")
      else:
        msrc.append(f"{self._render_dtype(b[1][0].dtype)} val{i}; read(0, &val{i}, {b[1][0].dtype.itemsize});")
    msrc.append("unsigned int st = inscount();")
    params = [(f'(void*)buf{i}' if b[1][0].addrspace == AddrSpace.GLOBAL else f'val{i}') for i,b in enumerate(bufs)]
    msrc.append(f"{function_name}({', '.join(params)});")
    msrc.append("unsigned int et = inscount() - st; write(1, &et, sizeof(et));")
    for i,b in enumerate(bufs):
      if b[1][0].addrspace == AddrSpace.GLOBAL: msrc.append(f"write(1, buf{i}, {b[1][0].max_numel()*b[1][0].dtype.itemsize});")
    msrc.append('exit(0); }')
    return '\n'.join(msrc)

class DSPDevice(Compiled):
  renderers = [MockDSPRenderer, DSPLLVMRenderer] if getenv("MOCKDSP") else [DSPRenderer, DSPLLVMRenderer, MockDSPRenderer]
  def __init__(self, device:str=""):
    self.mock, self.overread = bool(getenv("MOCKDSP")), 512
    if self.mock: super().__init__(device, DSPAllocator(self), MockDSPProgram)
    else:
      self.ion_fd = os.open('/dev/ion', os.O_RDONLY)
      super().__init__(device, DSPAllocator(self), DSPProgram)
      fastrpc_shell = memoryview(bytearray(pathlib.Path('/dsp/cdsp/fastrpc_shell_3').read_bytes()))
      self.shell_buf = self.allocator.alloc(round_up(fastrpc_shell.nbytes, 0x1000), BufferSpec(nolru=True)).buf
      ctypes.memmove(self.shell_buf.va_addr, mv_address(fastrpc_shell), fastrpc_shell.nbytes)

      self.init_dsp()
      RPCListener(self).start()

  def open_lib(self, lib):
    self.binded_lib, self.binded_lib_off = lib, 0
    fp = "file:///tinylib?entry&_modver=1.0&_dom=cdsp\0"
    pra, _, _, _ = rpc_prep_args(ins=[memoryview(array.array('I', [len(fp), 0xff])), memoryview(bytearray(fp.encode()))],
                                 outs=[o1:=memoryview(bytearray(0x8)), o2:=memoryview(bytearray(0xff))])
    qcom_dsp.FASTRPC_IOCTL_INVOKE(self.rpc_fd, handle=0, sc=rpc_sc(method=0, ins=2, outs=2), pra=pra)
    if o1.cast('i')[1] < 0: raise RuntimeError(f"Cannot open lib: {o2.tobytes().decode()}")
    return o1.cast('I')[0]

  def close_lib(self, handle):
    pra, _, _, _ = rpc_prep_args(ins=[memoryview(array.array('I', [handle, 0xff]))], outs=[memoryview(bytearray(0x8)), memoryview(bytearray(0xff))])
    qcom_dsp.FASTRPC_IOCTL_INVOKE(self.rpc_fd, handle=0, sc=rpc_sc(method=1, ins=1, outs=2), pra=pra)

  def exec_lib(self, lib, sc, args, fds, attrs):
    def _exec_lib():
      handle = self.open_lib(lib)
      qcom_dsp.FASTRPC_IOCTL_INVOKE_ATTRS(self.rpc_fd, fds=fds, attrs=attrs, inv=qcom_dsp.struct_fastrpc_ioctl_invoke(handle=handle, sc=sc, pra=args))
      self.close_lib(handle)
    try: _exec_lib()
    except (OSError, PermissionError):
      # DSP might ask for a connection reset or just fail with operation not permitted, try to reset connection.
      self.init_dsp()
      try: _exec_lib()
      except (OSError, PermissionError) as e: raise RuntimeError(e)

  def init_dsp(self):
    if hasattr(self, 'rpc_fd'):
      with contextlib.suppress(OSError):
        qcom_dsp.FASTRPC_IOCTL_INVOKE(self.rpc_fd, handle=4, sc=rpc_sc(method=2, ins=0, outs=0)) # pylint: disable=access-member-before-definition
      os.close(self.rpc_fd) # pylint: disable=access-member-before-definition

    self.rpc_fd: int = os.open('/dev/adsprpc-smd', os.O_RDONLY | os.O_NONBLOCK)
    qcom_dsp.FASTRPC_IOCTL_GETINFO(self.rpc_fd, 3)
    qcom_dsp.FASTRPC_IOCTL_CONTROL(self.rpc_fd, req=0x3)
    qcom_dsp.FASTRPC_IOCTL_INIT(self.rpc_fd, flags=0x1, file=self.shell_buf.va_addr, filelen=self.shell_buf.size, filefd=self.shell_buf.share_info.fd)
    qcom_dsp.FASTRPC_IOCTL_INVOKE(self.rpc_fd, handle=3, sc=rpc_sc(method=3, ins=0, outs=0))

class RPCListener(threading.Thread):
  def __init__(self, device:DSPDevice):
    super().__init__()
    self.device, self.daemon = device, True

  def run(self):
    # Setup initial request arguments.
    context, status, TINYFD = 0, 0xffffffff, 0xffff
    req_args, _, _, _ = rpc_prep_args(ins=[msg_send:=memoryview(bytearray(0x10)).cast('I'), out_buf:=memoryview(bytearray(0x10000)).cast('I')],
                                      outs=[msg_recv:=memoryview(bytearray(0x10)).cast('I'), in_buf:=memoryview(bytearray(0x10000)).cast('I')])
    req_args[1].buf.len = 0

    while True:
      # Update message request and send it.
      msg_send[:] = array.array('I', [context, status, req_args[1].buf.len, in_buf.nbytes])

      try: qcom_dsp.FASTRPC_IOCTL_INVOKE(self.device.rpc_fd, handle=0x3, sc=0x04020200, pra=req_args)
      except OSError: continue # retry

      context, inbufs, outbufs = msg_recv[0], ((sc:=msg_recv[2]) >> 16) & 0xff, (msg_recv[2] >> 8) & 0xff

      in_ptr, out_ptr, objs = mv_address(in_buf), mv_address(out_buf), []
      for i in range(inbufs + outbufs):
        obj_ptr = round_up(in_ptr + 4, 8) if i < inbufs else round_up(out_ptr + 4, 8)
        objs.append(to_mv(obj_ptr, obj_size:=to_mv(in_ptr, 4).cast('I')[0]))
        if i < inbufs: in_ptr = obj_ptr + obj_size
        else:
          to_mv(out_ptr, 4).cast('I')[0] = obj_size
          out_ptr = obj_ptr + obj_size
          in_ptr += 4

      in_args, out_args = objs[:inbufs], objs[inbufs:]
      req_args[1].buf.len = out_ptr - mv_address(out_buf)

      status = 0 # reset status, will set if error
      if sc == 0x20200: pass # greating
      elif sc == 0x13050100: # open
        try: out_args[0].cast('I')[0] = TINYFD if (name:=in_args[3].tobytes()[:-1].decode()) == "tinylib" else os.open(name, os.O_RDONLY)
        except OSError: status = 1
      elif sc == 0x3010000:
        if (fd:=in_args[0].cast('I')[0]) != TINYFD: os.close(fd)
      elif sc == 0x9010000: # seek
        if (fd:=in_args[0].cast('I')[0]) == TINYFD:
          assert in_args[0].cast('I')[2] == qcom_dsp.APPS_STD_SEEK_SET, "Supported only SEEK_SET"
          res, self.device.binded_lib_off = 0, in_args[0].cast('I')[1]
        else: res = os.lseek(fd, in_args[0].cast('I')[1], in_args[0].cast('I')[2])
        status = 0 if res >= 0 else res
      elif sc == 0x4010200: # read
        if (fd:=in_args[0].cast('I')[0]) == TINYFD:
          buf = self.device.binded_lib[self.device.binded_lib_off:self.device.binded_lib_off+in_args[0].cast('I')[1]]
          self.device.binded_lib_off += len(buf)
        else: buf = os.read(fd, in_args[0].cast('I')[1])
        out_args[1][:len(buf)] = buf
        out_args[0].cast('I')[0:2] = array.array('I', [len(buf), int(len(buf) == 0)])
      elif sc == 0x1f020100: # stat
        stat = os.stat(in_args[1].tobytes()[:-1].decode())
        out_stat = qcom_dsp.struct_apps_std_STAT.from_address(mv_address(out_args[0]))
        for f in out_stat._real_fields_: out_stat.__setattr__(f[0], int(getattr(stat, f"st_{f[0]}", 0)))
      elif sc == 0x2010100: # mmap
        st = qcom_dsp.FASTRPC_IOCTL_MMAP(self.device.rpc_fd, fd=-1, flags=in_args[0].cast('I')[2], vaddrin=0, size=in_args[0].cast('Q')[3])
        out_args[0].cast('Q')[0:2] = array.array('Q', [0, st.vaddrout])
      else: raise RuntimeError(f"Unknown op: {sc=:X}")

# ***** mock DSP *****

mockdsp_boilerplate = '''/* DSP boilerplate */ static long syscall(long r0, long r1, long r2, long r3, long r4, long r5, long r6) {
long retval; __asm__ volatile("r0 = %1; r1 = %2; r2 = %3; r3 = %4; r4 = %5; r5 = %6; r6 = %7; trap0(#1); %0 = r0" : "=r" (retval)
  : "r" (r0), "r" (r1), "r" (r2), "r" (r3), "r" (r4), "r" (r5), "r" (r6) : "r0", "r1", "r2", "r3", "r4", "r5", "r6"); return retval; }
static int read(int fd, void* buf, int len) {{ return syscall(fd, (long)buf, len, 0, 0, 0, 63); }}
static int write(int fd, void* buf, int len) {{ return syscall(fd, (long)buf, len, 0, 0, 0, 64); }}
static int exit(int ret) {{ return syscall(ret, 0, 0, 0, 0, 0, 93); }}
static unsigned int inscount(void) {{ unsigned int ret; __asm__ volatile(".word 0x6a15c000; %0 = R0" : "=r" (ret) : : "r0"); return ret; }}
static void *mmap2(void *addr, unsigned int length, int prot, int flags, int fd, unsigned long offset) {{
return (void*)syscall((long)addr, length, prot, flags, fd, offset, 222); }}'''

# the LLVM mock entry calls these by name, so they must be external symbols
mockdsp_shim = '''/* DSP mock syscall shim */ static long dsp_syscall(long r0, long r1, long r2, long r3, long r4, long r5, long r6) {
long retval; __asm__ volatile("r0 = %1; r1 = %2; r2 = %3; r3 = %4; r4 = %5; r5 = %6; r6 = %7; trap0(#1); %0 = r0" : "=r" (retval)
  : "r" (r0), "r" (r1), "r" (r2), "r" (r3), "r" (r4), "r" (r5), "r" (r6) : "r0", "r1", "r2", "r3", "r4", "r5", "r6"); return retval; }
int read(int fd, void* buf, int len) { return dsp_syscall(fd, (long)buf, len, 0, 0, 0, 63); }
int write(int fd, void* buf, int len) { return dsp_syscall(fd, (long)buf, len, 0, 0, 0, 64); }
int exit(int ret) { return dsp_syscall(ret, 0, 0, 0, 0, 0, 93); }
unsigned int inscount(void) { unsigned int ret; __asm__ volatile(".word 0x6a15c000; %0 = R0" : "=r" (ret) : : "r0"); return ret; }
void *mmap2(void *addr, unsigned int length, int prot, int flags, int fd, unsigned long offset) {
return (void*)dsp_syscall((long)addr, length, prot, flags, fd, offset, 222); }'''

class MockDSPProgram(Program[DSPDevice]):
  def __init__(self, dev:DSPDevice, obj:TinyELF, links=None): self.lib, self.signature = obj.lib, obj.signature
  def __call__(self, *args, global_size:tuple[int,int,int]=(1,1,1), local_size:tuple[int,int,int]=(1,1,1), wait=False, **kw):
    with tempfile.NamedTemporaryFile(suffix=".out") as dsp_lib:
      dsp_lib.write(self.lib)
      dsp_lib.flush()
      os.chmod(dsp_lib.name, 0o0777)
      try:
        proc = subprocess.run(["qemu-hexagon-static", *(['-strace'] if DEBUG >= 5 else []), dsp_lib.name],
          input=b''.join(struct.pack(unwrap(dt.fmt), x) if a is AddrSpace.ALU else bytes(to_mv(x.va_addr, x.size))
                         for x,(_,a,dt,_) in zip(args, self.signature)),
          stdout=subprocess.PIPE, check=True, timeout=30)
      except subprocess.TimeoutExpired as e:
        raise RuntimeError(f"qemu-hexagon-static timed out after {e.timeout}s") from e
    offset = 4
    for x in (x for x,(_,a,_,_) in zip(args, self.signature) if a is not AddrSpace.ALU):
      to_mv(x.va_addr, x.size)[:] = proc.stdout[offset:offset+x.size]
      offset += x.size
    assert offset == len(proc.stdout)
    return struct.unpack("I", proc.stdout[0:4])[0] / 1e9  # pretend it's 1 Ghz, but this is an inscount, not a time
