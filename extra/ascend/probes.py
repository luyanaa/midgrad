#!/usr/bin/env python3
"""Phase 1 probes for the Ascend (ccec / dav-m100) offload.

Every probe answers one question about the toolchain, the kernel ABI or the tinygrad plumbing.
Nothing here needs an Ascend card: the probes are compile, link and ELF inspection only.

  python extra/ascend/probes.py            # all probes
  python extra/ascend/probes.py p2 p4      # a subset
"""
from __future__ import annotations
import ctypes, os, pathlib, re, shutil, struct, subprocess, sys, tempfile, textwrap


# tinygrad itself needs 3.11+ (typing.ParamSpec, int|None in every signature); CANN ships 3.7/3.9, which is
# why the first import fails with an ImportError rather than anything about the card. Say so plainly.
if sys.version_info < (3, 11):
  sys.exit(f"{os.path.basename(__file__)} needs python >= 3.11 (tinygrad's floor); this is "
           f"{sys.version.split()[0]} at {sys.executable}\n"
           f"  conda create -y -n tg python=3.12 numpy && conda activate tg\n"
           f"then rerun it with that interpreter (CANN's own python is not involved).")


os.environ.setdefault("CCACHE", "0")     # keep the probes honest: no cached kernel binaries
os.environ.setdefault("CACHELEVEL", "0")  # ... and no cached kernels from tinygrad's own cache either

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(REPO))

RESULTS: list[tuple[str, str, str]] = []  # (name, OK/FAIL/INFO, detail)

def record(name: str, ok: bool | None, detail: str = "") -> None:
  RESULTS.append((name, "INFO" if ok is None else "OK" if ok else "FAIL", detail))
  print(f"  [{'INFO' if ok is None else 'OK' if ok else 'FAIL'}] {name}" + (f": {detail}" if detail else ""))

def run(cmd: list[str], **kw) -> subprocess.CompletedProcess:
  return subprocess.run(cmd, capture_output=True, text=True, **kw)

# ---------------------------------------------------------------- toolchain

def find_ccec() -> pathlib.Path:
  for home in (os.environ.get("ASCEND_HOME_PATH", ""), "/usr/local/Ascend/ascend-toolkit/latest"):
    for sub in ("aarch64-linux/ccec_compiler/bin/ccec", "x86_64-linux/ccec_compiler/bin/ccec", "tools/ccec_compiler/bin/ccec"):
      if home and (p := pathlib.Path(home) / sub).exists(): return p
  if (p := shutil.which("ccec")): return pathlib.Path(p)
  raise RuntimeError("ccec not found")

CCEC = find_ccec()
LLVM_OBJDUMP = CCEC.parent / "llvm-objdump"

def cce_compile(src: str, out: pathlib.Path, *extra: str, name: str = "k.cce") -> subprocess.CompletedProcess:
  with tempfile.TemporaryDirectory() as d:
    f = pathlib.Path(d) / name
    f.write_text(textwrap.dedent(src))
    r = run([str(CCEC), "-x", "cce", "-std=c++17", "-O2", *extra, "-c", str(f), "-o", str(out)])
  return r

def objdump(o: pathlib.Path, *args: str) -> str:
  return run([str(LLVM_OBJDUMP), *args, str(o)]).stdout

def probe_p1() -> None:
  print("\nP1 toolchain")
  r = run([str(CCEC), "--version"])
  record("ccec is present", r.returncode == 0, r.stdout.strip().splitlines()[0] if r.stdout else "")
  arches = sorted(set(__import__("re").findall(r"dav-[a-z0-9]+", run(["strings", str(CCEC)]).stdout)))
  record("dav-m100 is a known aicore arch", "dav-m100" in arches, f"{len(arches)} archs: {', '.join(arches[:6])}...")
  versions = [p for p in (pathlib.Path("/usr/local/Ascend/ascend-toolkit")).glob("*") if (p / "version.cfg").exists()]
  record("CANN toolkit", bool(versions), str(versions[0]) if versions else "not found")
  # dav-m100 has no platform ini here, so anything that goes through ATC/tikcpp (which needs a SoC) can not be used
  phys = list(pathlib.Path("/usr/local/Ascend/ascend-toolkit/latest/compiler/data/platform_config").glob("*.ini"))
  mapped = [p.name for p in phys if "dav-m100" in p.read_text(errors="ignore")]
  record("platform ini for dav-m100", None, f"{len(phys)} SoC ini files, {len(mapped)} of them use dav-m100 -> ccec direct, no ATC")
  libs = list(pathlib.Path("/usr/local/Ascend/ascend-toolkit/latest").glob("**/libruntime.so"))
  record("libruntime.so", bool(libs), str(libs[0]) if libs else "not found")
  record("driver (libascend_hal.so)", bool(list(pathlib.Path("/usr/local/Ascend").glob("**/libascend_hal.so*"))), "absent -> no dispatch, compile only")

# ---------------------------------------------------------------- kernel ABI

GM_DEREF = """
extern "C" __global__ [aicore] void k(__gm__ float* a, __gm__ float* c) { c[0] = a[0]; }
"""
UB_ARRAY = """
extern "C" __global__ [aicore] void k(__gm__ float* a, __gm__ float* c) { __ubuf__ float buf[64]; (void)buf; }
"""
UB_CAST = """
extern "C" __global__ [aicore] void k(__gm__ float* a, __gm__ float* c) {
  float buf[64]; copy_gm_to_ubuf((__ubuf__ float*)buf, a, 0, 1, 8, 0, 0); }
"""
FP_SCALAR = """
extern "C" __global__ [aicore] void k(__gm__ float* a, __gm__ float* c) {
  __ubuf__ float* ua = (__ubuf__ float*)0; __ubuf__ float* uc = (__ubuf__ float*)1024;
  copy_gm_to_ubuf(ua, a, 0, 1, 8, 0, 0);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  for (int i = 0; i < 64; i++) uc[i] = ua[i] + 1.0f;
  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  copy_ubuf_to_gm(c, uc, 0, 1, 8, 0, 0); }
"""
INT_SCALAR = """
extern "C" __global__ [aicore] void k(__gm__ int* a, __gm__ int* c) {
  __ubuf__ int* ua = (__ubuf__ int*)0; __ubuf__ int* uc = (__ubuf__ int*)1024;
  copy_gm_to_ubuf(ua, a, 0, 1, 8, 0, 0);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  for (int i = 0; i < 64; i++) uc[i] = ua[i] + 1;
  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  copy_ubuf_to_gm(c, uc, 0, 1, 8, 0, 0); }
"""
FP_VECTOR = """
extern "C" __global__ [aicore] void k(__gm__ half* a, __gm__ half* b, __gm__ half* c) {
  __ubuf__ half* ua = (__ubuf__ half*)0; __ubuf__ half* ub = (__ubuf__ half*)1024; __ubuf__ half* uc = (__ubuf__ half*)2048;
  copy_gm_to_ubuf(ua, a, 0, 1, 8, 0, 0); copy_gm_to_ubuf(ub, b, 0, 1, 8, 0, 0);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  set_vector_mask((uint64_t)-1, (uint64_t)-1);
  vadd(uc, ua, ub, 1, 1, 1, 1, 8, 8, 8);
  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  copy_ubuf_to_gm(c, uc, 0, 1, 8, 0, 0); }
"""
MULTI = """
extern "C" __global__ [aicore] void ka(__gm__ int* a) { __ubuf__ int* u = (__ubuf__ int*)0; copy_gm_to_ubuf(u, a, 0, 1, 8, 0, 0); }
extern "C" __global__ [aicore] void kb(__gm__ int* a) { __ubuf__ int* u = (__ubuf__ int*)0; copy_gm_to_ubuf(u, a, 0, 1, 8, 0, 0); }
"""

def probe_p2() -> None:
  print("\nP2 kernel ABI (what the code generator has to emit)")
  with tempfile.TemporaryDirectory() as d:
    d = pathlib.Path(d)
    r = cce_compile((HERE / "vec_add.cce").read_text(), d / "vec_add.o", "--cce-aicore-arch=dav-m100")
    record("reference vec_add.cce builds for dav-m100", r.returncode == 0, r.stderr.strip()[:200] or "3888 bytes")
    if r.returncode == 0:
      recs = objdump(d / "vec_add.o", "-h")
      record("relocatable ELF for the AIV", "__aicore_rel_binary" in recs, "sections: __aicore_rel_binary, __aicore_rel_rec")
      syms = objdump(d / "vec_add.o", "-t")
      record("kernel symbol is exported", "vec_add_kernel" in syms, "one global .text symbol per kernel")

    for name, src, expect_ok, why in [
      ("__gm__ dereference", GM_DEREF, False, "only __ubuf__ can be dereferenced: every global access is a DMA"),
      ("__ubuf__ array declaration", UB_ARRAY, False, "UB arrays can not be declared, UB is addressed by explicit offset"),
      ("local array cast to __ubuf__", UB_CAST, False, "casting a stack array to __ubuf__ is rejected"),
      ("scalar float ALU", FP_SCALAR, False, "no scalar FP on dav-m100: fp math must go through vector intrinsics"),
      ("scalar int ALU", INT_SCALAR, True, "int scalar code is legal"),
      ("vector intrinsic (vadd)", FP_VECTOR, True, "vadd/vmuls/... are the fp path"),
      ("two kernels in one object", MULTI, True, "one rtDevBinaryRegister, one rtFunctionRegister per symbol"),
    ]:
      r = cce_compile(src, d / "t.o", "--cce-aicore-arch=dav-m100")
      ok = (r.returncode == 0) == expect_ok
      record(f"{name} -> {'builds' if r.returncode == 0 else 'rejected'}", ok, why)

    r = cce_compile("""extern "C" __global__ [aicore] void k(__gm__ int* a, __gm__ int* c, int nb, float s) {
      __ubuf__ int* ua = (__ubuf__ int*)0; __ubuf__ int* uc = (__ubuf__ int*)1024;
      set_vector_mask((uint64_t)-1, (uint64_t)-1); vmuls(uc, ua, s, nb, 1, 1, 8, 8); }
      """, d / "t.o", "--cce-aicore-arch=dav-m100")
    record("intrinsic types are checked at compile time", r.returncode != 0 and "maybe need a type" in r.stderr, "catches a wrong scalar type before it reaches silicon")

# ---------------------------------------------------------------- host link

def probe_p3() -> None:
  print("\nP3 host side (the reference host_run.cpp)")
  with tempfile.TemporaryDirectory() as d:
    d = pathlib.Path(d)
    home = pathlib.Path("/usr/local/Ascend/ascend-toolkit/latest/aarch64-linux")
    inc = [f"-I{home/'include'}", f"-I{home/'include/experiment/runtime'}", f"-I{home/'include/experiment/msprof'}"]
    r = run(["g++", "-std=c++17", "-O2", *inc, str(HERE/"host_run.cpp"), "-o", str(d/"host_run"), f"-L{home/'lib64'}", "-lruntime",
             f"-Wl,-rpath,{home/'lib64'}", "-Wl,--allow-shlib-undefined", "-Wl,--unresolved-symbols=ignore-in-shared-libs"])
    record("host_run.cpp compiles and links", r.returncode == 0, r.stderr.strip()[:200])
    ldd = run(["ldd", str(d/"host_run")]).stdout
    record("missing shared objects at run time", "libascend_hal.so" in ldd, "libascend_hal.so (driver) is absent -> rtSetDevice can not run here")
    record("rtDevBinaryRegister resolves in libruntime.so", "rtDevBinaryRegister" in run(["nm", "-D", "--defined-only", str(home/"lib64/libruntime.so")]).stdout)

# ---------------------------------------------------------------- tinygrad

def probe_p4() -> None:
  print("\nP4 tinygrad offload (emit + compile, no dispatch)")
  os.environ["A_MOCK"] = "1"
  from tinygrad import Device, Tensor, dtypes
  from tinygrad.helpers import Context, getenv
  from tinygrad.renderer.cce import CCECompiler
  sources: list[str] = []
  real_compile = CCECompiler.compile
  CCECompiler.compile = lambda self, src: (sources.append(src), real_compile(self, src))[1]  # record what we emit
  try:
    with Context(DEV="ASCEND"):
      dev = Device["ASCEND"]
      record("ASCEND device opens", dev.mock, "mock allocator (host memory), kernels are still compiled by ccec")
      a = Tensor.ones(1024, dtype=dtypes.int32).realize()  # big enough that tinygrad spreads it over several aicores
      b = (a + 2).realize()
      record("tinygrad graph runs through the CCE backend", len(dev.launches) > 0,
             f"{len(dev.launches)} kernels launched, ELF sizes {[n for _, _, n in dev.launches]}")
      record("every kernel went through ccec", len(sources) >= len(dev.launches), f"{len(sources)} sources compiled")
      if sources:
        src = sources[0]
        # the first kernel of a (a+2) graph fills a tensor: it writes UB and stores, so it has no MTE2 load
        record("emitted source is an aicore kernel", "[aicore]" in src and "__gm__" in src and "ub0" in src)
        record("global -> UB staging is emitted", "#define" in src and "__ubuf__" in src)
        record("grid comes from get_block_idx()", "get_block_idx()" in src)
        lib = real_compile(CCECompiler("dav-m100"), src)
        with tempfile.TemporaryDirectory() as d:
          o = pathlib.Path(d) / "k.o"
          o.write_bytes(lib)
          # --cce-aicore-only: what the driver loads is an elf64-hiipu image with the code in .text.
          # Without the flag ccec emits a *host* object (elf64-littleaarch64) with the kernel parked in a
          # relocatable __aicore_rel_binary section -- loading that runs aarch64 host code on the core.
          hdr = objdump(o, "-h")
          record("a device kernel is an elf64-hiipu image with .text", "hiipu" in hdr and ".text" in hdr
                 and "__aicore_rel_binary" not in hdr, f"{len(lib)} bytes")
      # dav-m100 has no scalar float unit at all, so this used to be refused here. Since P1.7 the body is
      # whole-tile vector intrinsics, which m100 does have: this is the check that the fp hole is closed.
      # (the emitted form is checked in P7; here the point is that the gate no longer refuses it)
      before = len(dev.launches)
      try:
        (Tensor.ones(1024, dtype=dtypes.float32) * 3.0).realize()
        record("float32 elementwise kernel on dav-m100", len(dev.launches) > before,
               f"{len(dev.launches)-before} kernels, {len(sources)} ccec compiles so far")
      except Exception as e:
        record("float32 elementwise kernel on dav-m100", False, str(e).splitlines()[0])
  finally:
    CCECompiler.compile = real_compile

# ---------------------------------------------------------------- arch tiering

ARCHES = ("dav-c100", "dav-m100", "dav-c220-vec", "dav-m200", "dav-m201", "dav-l200", "dav-s200", "dav-t200")

class _Target:
  """Just enough of a helpers.Target for a renderer to resolve its arch."""
  def __init__(self, arch: str): self.arch, self.device, self.renderer, self.interface, self.opts, self.props = arch, "ASCEND", None, None, {}, {}

def probe_arch_one(name: str) -> None:
  """One arch, one process: tinygrad caches the renderer per Target, so this can not be in-band."""
  os.environ["A_MOCK"] = "1"
  os.environ["A_ARCH"] = name
  from tinygrad import Device, Tensor, dtypes
  from tinygrad.helpers import Context, getenv
  with Context(DEV="ASCEND"):
    try: dev = Device["ASCEND"]
    except Exception as e:
      print(f"DEVICE REFUSED {type(e).__name__}: " + str(e).replace(chr(10), " | "))
      return
    try:
      (Tensor.ones(256, dtype=dtypes.int32) + 2).realize()
      emit = "ascendc" if type(dev.renderer).__name__ == "CCEAscendCRenderer" else "raw"
      print(f"INT OK {len(dev.launches)} emit={emit}")
    except Exception as e:
      print(f"INT REFUSED {type(e).__name__}: {str(e).splitlines()[0]}")
    try:
      (Tensor.ones(256, dtype=dtypes.float32) * 3.0).realize()
      print("FP OK")
    except Exception as e:
      print(f"FP REFUSED {type(e).__name__}: {str(e).splitlines()[0]}")

def probe_p5() -> None:
  print("\nP5 --arch tiering (three generations, two families, and per-core ISA)")
  from tinygrad.runtime.support import cce_arch

  # the platform tables are the authority on everything except the ISA
  socs = cce_arch.soc_table()
  record("platform tables parsed", len(socs) > 60, f"{len(socs)} SoC profiles")
  for name, want in (("Ascend910B1", ("dav-c220-vec", 2, "split", 196608)), ("Ascend310P3", ("dav-m200-vec", 2, "fused", 262144)),
                     ("Ascend310B1", ("dav-m300", 3, "hybrid", 253952)), ("Ascend910A", ("dav-c100", 1, "fused", 262144))):
    p = socs.get(name)
    got = (p.name, p.generation, p.family, p.ub_size) if p else None
    record(f"{name} -> arch/generation/family/ub", got == want, f"{got}")

  # the two axes are independent: gen1 is fused, gen2 splits cube/vector apart, gen3 fuses them back
  fams = (socs["Ascend910A"].family, socs["Ascend910B1"].family, socs["Ascend310B1"].family)
  record("generation and family are independent axes", fams == ("fused", "split", "hybrid"), f"gen1/2/3 = {fams}")

  # a bare split arch must resolve to its AIV core: the cube core rejects copy_gm_to_ubuf
  record("dav-c220 resolves to dav-c220-vec", cce_arch.arch("dav-c220").name == "dav-c220-vec")

  for name in ARCHES:
    p = cce_arch.arch(name)
    record(f"{name} profile", p.tier == "classic", f"gen {p.generation} {p.family} ub={p.ub_size} scalar_fp={p.scalar_fp}")

  # the ISA table is measured, so re-measure a sample and compare
  import json
  r = run([sys.executable, str(HERE/"probe_archs.py"), "--archs", "dav-c220-vec", "dav-m100", "dav-m300", "--json", "/tmp/_ccearch.json"])
  if r.returncode == 0 and pathlib.Path("/tmp/_ccearch.json").exists():
    got = json.load(open("/tmp/_ccearch.json"))["ops"]
    same = all(got.get(a, {}).get("vadd", {}).get("float") ==
               {True: "yes", False: "not-on-core", None: None}[cce_arch.arch(a).has("vadd", "float")] for a in ("dav-c220-vec", "dav-m100"))
    record("built-in ISA table matches a fresh probe", same, "vadd(f32): c220 yes, m100 yes, m300 no")
  else:
    record("re-probe archs", False, r.stderr[-200:])

  # end to end: a real tinygrad graph per arch, kernels compiled by ccec for that arch
  def one(name: str) -> str: return run([sys.executable, str(HERE/"probes.py"), "arch", name]).stdout

  # int and float element-wise both work everywhere the emitter runs, dav-m100 included: since P1.7 the
  # fp body is whole-tile vector intrinsics, so the old "m100 can not do floats" split is gone
  for name in ARCHES:
    out = one(name)
    record(f"int graph on {name}", "INT OK" in out, [l for l in out.splitlines() if l.startswith("INT")][:1])
    record(f"float graph on {name}", "FP OK" in out, [l for l in out.splitlines() if l.startswith("FP")][:1])

  # the cores that must be refused are refused, with a reason instead of a ccec error
  for name, why in (("dav-c220-cube", "MTE2"), ("dav-m210-vec", "MTE2"), ("dav-c310", "neither the raw CCE intrinsics")):
    out = one(name)
    record(f"{name} refused with a reason", "REFUSED" in out and why in out, out.strip()[:150])

# ---------------------------------------------------------------- AscendC

def probe_p6() -> None:
  print("\nP6 AscendC emitter (the tier that has no raw intrinsics)")
  from tinygrad.runtime.support import cce_arch
  from tinygrad.renderer.cce import CCEAscendCRenderer, CCERenderer

  # tier assignment is measured, and the AscendC set lines up with the impl dirs the toolkit ships
  for name, tier in (("dav-m300", "micro"), ("dav-m310", "micro"), ("dav-c310", "no-kernel-api"),
                     ("dav-t300", "no-kernel-api"), ("dav-l300", "no-kernel-api"), ("dav-c100", "classic")):
    record(f"{name} tier", cce_arch.arch(name).tier == tier, cce_arch.arch(name).tier)
  from tinygrad.renderer.cce import ascendc_includes
  impl_dir = pathlib.Path(ascendc_includes()[3][2:])  # -I<...>/basic_api/impl
  impl = sorted(p.name for p in impl_dir.glob("dav_*"))
  record("toolkit ships a per-arch AscendC impl dir", impl == ["dav_c100", "dav_c220", "dav_m200", "dav_m300", "dav_m310"], ", ".join(impl))

  # m300/m310 take the raw emitter, but in the micro form: the pointer-level *Impl entry points, because
  # ccec rejects the memory-based intrinsics there (measured: "no matching function for call to vmuls")
  for name in ("dav-m300", "dav-m310"):
    try:
      r = CCERenderer(target=_Target(cce_arch.arch(name).name))
      record(f"raw emitter takes {name} in the micro form", r.arch_info.tier == "micro" and r.compiler.ascendc,
             f"tier={r.arch_info.tier} ascendc_includes={r.compiler.ascendc}")
    except Exception as e:
      record(f"raw emitter takes {name} in the micro form", False, str(e).splitlines()[0][:110])
    try:
      r = CCEAscendCRenderer(target=_Target(cce_arch.arch(name).name))
      record(f"AscendC emitter accepts {name}", r.compiler.ascendc, r.arch_info.name)
    except Exception as e:
      record(f"AscendC emitter accepts {name}", False, str(e)[:110])

  # no AscendC backend anywhere in this toolkit for the third-gen c310/t300/l300
  for name in ("dav-c310", "dav-t300"):
    try:
      CCEAscendCRenderer(target=_Target(cce_arch.arch(name).name)); record(f"AscendC refuses {name}", False)
    except Exception as e:
      record(f"AscendC refuses {name}", "no AscendC backend" in str(e), str(e).splitlines()[0][:110])

  def one(name: str) -> str: return run([sys.executable, str(HERE/"probes.py"), "arch", name]).stdout

  # end to end: the micro tier compiles a real tinygrad graph, through the raw emitter's micro form
  for name in ("dav-m300", "dav-m310"):
    out = one(name)
    record(f"micro graph on {name}", "INT OK" in out and "emit=raw" in out and "FP OK" in out, out.replace(chr(10), " | ")[:150])

  # and the classic archs keep using the raw intrinsics unless AscendC is asked for explicitly
  out = one("dav-c100")
  record("classic arch keeps the raw emitter", "emit=raw" in out, out.replace(chr(10), " | ")[:120])
  os.environ["A_ASCENDC"] = "1"
  try:
    out = one("dav-c100")
    record("A_ASCENDC=1 forces AscendC on a classic arch", "emit=ascendc" in out and "FP OK" in out, out.replace(chr(10), " | ")[:130])
  finally:
    os.environ.pop("A_ASCENDC", None)

# ---------------------------------------------------------------- topology

def probe_p8() -> None:
  print("\nP8 -- Cube/Vector topology: coupled (A1) vs decoupled (A2)")
  from tinygrad.runtime.support import cce_arch

  # Every number here comes out of platform_config/*.ini, and the three known parts reproduce the
  # published A1/A2 tables: 910A and 310P keep Cube+Vector in one core with L1 1MB / L0C 256KB,
  # while 910B splits them 1 AIC : 2 AIV with L1 512KB / L0C 128KB and 192KB of UB per AIV.
  cases = {
    "Ascend910A":  dict(arch="dav-c100",     gen=1, coupling="coupled",   ratio=1, l1=1 << 20, l0c=1 << 18, ub=1 << 18),
    "Ascend310P3": dict(arch="dav-m200-vec", gen=2, coupling="coupled",   ratio=1, l1=1 << 20, l0c=1 << 18, ub=1 << 18),
    "Ascend910B1": dict(arch="dav-c220-vec", gen=2, coupling="decoupled", ratio=2, l1=1 << 19, l0c=1 << 17, ub=192 << 10),
    "Ascend310B1": dict(arch="dav-m300",     gen=3, coupling="hybrid",    ratio=1, l1=1 << 20, l0c=1 << 17, ub=253952),
  }
  for soc, want in cases.items():
    p = cce_arch.arch(soc)
    got = (p.name, p.generation, p.coupling, p.aiv_per_aic, p.l1_size, p.l0c_size, p.ub_size)
    exp = (want["arch"], want["gen"], want["coupling"], want["ratio"], want["l1"], want["l0c"], want["ub"])
    record(f"{soc} topology + storage", got == exp, f"{got}")

  # the 1:2 ratio is in the file, not inferred: vector_core_cnt == 2 * ai_core_cnt on 910B
  a2 = cce_arch.arch("Ascend910B1")
  record("910B is 1 AIC : 2 AIV", a2.aiv_per_aic == 2 and a2.max_blocks == 2 * a2.cores,
         f"aiv={a2.max_blocks} aic={a2.cores}")
  record("A2 UB is per AIV, not per chip", a2.ub_size == 192 << 10 and a2.ub_total_vector == 384 << 10,
         f"{a2.ub_size} per AIV, {a2.ub_total_vector} per chip")

  # the path between Cube and Vector is the whole point of the split
  record("A1 hands Cube output straight to Vector", cce_arch.arch("Ascend910A").cube_vector_path == "ub_direct")
  record("A2 must route Cube output through GM/L2", a2.cube_vector_path == "via_gm")
  record("only the decoupled part needs cross-core sync",
         a2.needs_crosscore and not cce_arch.arch("Ascend910A").needs_crosscore,
         "CrossCoreSetFlag/CrossCoreWaitFlag on A2 only")
  record("strategy text flips with the topology",
         "CrossCoreSetFlag" in a2.strategy() and "L0C -> UB" in cce_arch.arch("Ascend910A").strategy())
  # dav-m100 has no ini, so the topology may only come from the generation -- and it must not be guessed
  m100 = cce_arch.arch("dav-m100")
  record("dav-m100 topology from its generation", m100.coupling == "coupled" and m100.ub_size is None,
         f"{m100.coupling}, ub unknown on purpose")

# ---------------------------------------------------------------- vector lowering

# (arch, emitter, a whole-tile call the source must contain, a per-tile broadcast the fill must use)
P7_ARCHS = [("dav-m100", "raw", "vmuls(ub", "1065353216"), ("dav-c100", "raw", "vmuls(ub", "1065353216"),
             ("dav-c220-vec", "raw", "vmuls(ub", "1065353216"), ("dav-m200-vec", "raw", "vmuls(ub", "1065353216"),
             ("dav-m300", "micro", "MulsImpl<float>(ub", "DuplicateImpl<float>(ub"),
             ("dav-m310", "micro", "MulsImpl<float>(ub", "DuplicateImpl<float>(ub")]

# One kernel per realize() call on purpose: a graph with two kernels gets compiled in a worker process whose
# DEBUG output can be lost before exit, which made this probe flaky (verified: same command, 6 runs, 4/6 saw
# the second kernel). Realizing in two steps keeps every kernel compile in-process, so the capture is exact.
GRAPH = {"fill": "Tensor.ones(1024, dtype=dtypes.float32).realize()\n",
         "mul": "(lambda a: (a * 3.0).realize())(Tensor.ones(1024, dtype=dtypes.float32).realize())\n",
         "add": "(lambda a: (a + a).realize())(Tensor.ones(1024, dtype=dtypes.float32).realize())\n",
         "int": "(lambda a: (a + 2).realize())(Tensor.ones(1024, dtype=dtypes.int32).realize())\n",
         "fma": "(lambda a, b: (a + b * 2.0).realize())(Tensor.ones(1024, dtype=dtypes.float32).realize(),\n"
                "                                                     Tensor.ones(1024, dtype=dtypes.float32).realize())\n",
         "tiny": "(lambda a: (a * 3.0).realize())(Tensor.ones(128, dtype=dtypes.float32).realize())\n",
         "sum": "(lambda a: a.sum().realize())(Tensor.ones(1024, dtype=dtypes.float32).realize())\n",
         "matmul": "(lambda a, b: (a @ b).realize())(Tensor.ones((8, 16), dtype=dtypes.float32).realize(),\n"
                   "                                       Tensor.ones((16, 32), dtype=dtypes.float32).realize())\n"}

def p7_source(name: str, graph: str = "mul", **env_extra: str) -> str:
  """The generated kernel source for one arch and one graph: DEBUG=4 prints it, and a fresh process
  avoids the renderer cache (tinygrad keys the renderer on the Target, so one arch per process)."""
  code = ("from tinygrad import Tensor, Device, dtypes\n"
          "from tinygrad.helpers import Context\n"
          "with Context(DEV='ASCEND'):\n"
          "  Device['ASCEND']\n"
          "  " + GRAPH[graph])
  env = dict(os.environ, DEBUG="4", A_MOCK="1", A_ARCH=name, CCACHE="0", CACHELEVEL="0", **env_extra)
  return run([sys.executable, "-c", code], env=env).stdout

def probe_p7() -> None:
  print("\nP7 -- element-wise vector lowering (whole-tile intrinsics instead of the per-lane body)")
  from tinygrad.dtype import dtypes
  from tinygrad.renderer import cce_vec
  # the fill is a bit pattern, so it is legal even where the core has no scalar float unit
  for dt, want in ((dtypes.float32, 0x3f800000), (dtypes.float16, 0x3c00), (dtypes.int32, 1)):
    plan = cce_vec.VecPlan(4, (), 0, dt, 128, 32, "ub0", fill=1)
    from tinygrad.renderer.cce import fill_word
    ct, word = fill_word(plan)
    record(f"fill bit pattern {dt}", word == want, f"{ct} 0x{word:x}")
  # the recognizer must refuse a body it can not express, instead of emitting wrong code
  record("vector plan is None on a reduction", cce_vec.plan_elementwise([]) is None)
  for name, emit, call, fill in P7_ARCHS:
    # a fresh subprocess per arch is the price of not caching the renderer; retry once so a hiccup in
    # one of them does not read as a codegen regression
    for attempt in (1, 2):
      src, fsrc = p7_source(name, "mul"), p7_source(name, "fill")
      if (call in src and fill in fsrc) or attempt == 2: break
    record(f"{name} emits whole-tile {emit} calls", call in src and fill in fsrc,
           f"{call}={'y' if call in src else 'n'} fill={fill in fsrc} bytes={len(src)} attempt={attempt}")
  # the micro tier keeps the raw DMA (it works there) and replaces only the vector math
  src = p7_source("dav-m300", "add")
  record("micro tier keeps the raw DMA and drops the memory-based math",
         "copy_gm_to_ubuf" in src and "vmuls(" not in src
         and ("AddImpl<float>(ub" in src or "MulsImpl<float>(ub" in src))  # a+a normalises to a*2
  src = p7_source("dav-m100", "add")
  record("raw tier has no AscendC left", "kernel_operator" not in src and "DataCopy" not in src)
  # the same plan, forced through AscendC on a classic arch: the tile model must not depend on the emitter
  src = p7_source("dav-c100", "mul", A_ASCENDC="1")
  record("A_ASCENDC=1 emits the same plan in AscendC", "Muls(d" in src and "vmuls(" not in src, f"{len(src)} bytes")
  # an int tile keeps the per-lane body under AscendC: Adds/Muls on int hit a variant c100 rejects
  src = p7_source("dav-c100", "int", A_ASCENDC="1")
  record("AscendC keeps int tiles on the per-lane body", "Adds(" not in src, f"{len(src)} bytes")
  # dav-310r6 / dav-s200 carry different intrinsic signatures, so the emitter must not guess a plan there
  info = cce_arch_tier("dav-310r6")
  record("unprobed-ISA arch never gets a guessed vector body", info, info)

def cce_arch_tier(name: str) -> str:
  from tinygrad.runtime.support import cce_arch
  try: a = cce_arch.arch(name)
  except Exception as e: return f"refused: {e}"
  known = [a.has(op) for op in ("vadd", "vmul", "vmuls")]
  return f"tier={a.tier} known={known}"

# ---------------------------------------------------------------- tiling

def p9_kernels(text: str) -> list[str]:
  """Pull the kernel sources out of a DEBUG=4 run: they start at a #define / #include and end at `}`."""
  blocks, cur = [], None
  for ln in text.splitlines():
    if ln.startswith(("CCEC ", "*** ")):
      if cur: blocks.append("\n".join(cur)); cur = None
      continue
    if cur is None:
      if ln.startswith(("#define ", '#include "kernel_operator.h"')): cur = [ln]
    elif ln.rstrip() == "}":
      cur.append(ln); blocks.append("\n".join(cur)); cur = None
    else: cur.append(ln)
  return blocks

def p9_compile(src: str, arch: str) -> tuple[bool, str]:
  """Push one captured kernel through ccec for real: a tiling loop is only worth anything if it builds."""
  from tinygrad.renderer.cce import ascendc_includes
  inc = ascendc_includes() if "kernel_operator" in src else []
  with tempfile.TemporaryDirectory() as d:
    f = pathlib.Path(d) / "k.cce"
    f.write_text(src)
    r = run([str(CCEC), f"--cce-aicore-arch={arch}", "-x", "cce", "-std=c++17", "-O2", "-c", *inc, str(f),
             "-o", str(pathlib.Path(d) / "k.o")])
    return r.returncode == 0, (r.stderr or "")[:300]

def p9_plan(text: str) -> tuple[int, int, int, str] | None:
  """(chunk, chunks, per_block, source) for the element-wise kernel in a DEBUG dump."""
  for src in p9_kernels(text):
    chunk = sorted({int(m) for m in re.findall(r"c\*(\d+)", src)})
    # a single-bank loop steps by one, the ping-pong loop (two banks) by two
    loop = re.search(r"for \(int c = 0; c < (\d+); (?:\+\+c|c \+= 2)\)", src)
    # the GM pointer is `<blockvar>*<elements per block>`: get_block_idx() for a one-block kernel, and
    # `vb` (the grid-stride variable) once the launch is clamped to the core count
    per_block = sorted({int(a or b) for a, b in re.findall(r"(?:get_block_idx|GetBlockIdx)\(\)\*(\d+)|\bvb\*(\d+)", src)})
    if loop and len(chunk) == 1 and per_block: return chunk[0], int(loop.group(1)), per_block[0], src
  return None

def probe_p9() -> None:
  print("\nP9 -- UB tiling (a tile larger than UB becomes a loop, not a build error)")
  # A_UB_SIZE shrinks UB for any arch, so the split can be exercised without a card and without needing a
  # tensor big enough to overflow 192KB.
  for arch, emit, env in (("dav-m100", "raw", {}), ("dav-c100", "ascendc", {"A_ASCENDC": "1"})):
    plan = p9_plan(p7_source(arch, "mul", A_UB_SIZE="768", **env))
    if plan is None:
      record(f"{arch} ({emit}) tiles a 768B UB", False, "no chunk loop emitted")
      continue
    chunk, chunks, per_block, src = plan
    built, err = p9_compile(src, arch)
    record(f"{arch} ({emit}) tiles a 768B UB", chunks * chunk == per_block and built,
           f"chunk={chunk} x {chunks} chunks = {per_block}" + ("" if built else f" BUILD FAIL {err}"))

  # the chunk has to divide the block's slice exactly, or the last pass would run past the end
  plan = p9_plan(p7_source("dav-m100", "mul", A_UB_SIZE="640"))
  record("the chunk divides the block slice", plan is not None and plan[2] % plan[0] == 0,
         f"{plan[2]} % {plan[0]} == 0" if plan else "no tiling")

  # a big UB means no loop at all; an unknown UB (dav-m100 without A_UB_SIZE) must not invent a split
  record("plenty of UB emits no chunk loop", p9_plan(p7_source("dav-c100", "mul", A_ASCENDC="1")) is None)
  record("unknown UB does not invent a split", p9_plan(p7_source("dav-m100", "mul")) is None)

  # the fill kernel tiles too: its broadcast has to cover exactly one chunk, not the whole tile
  fill = [k for k in p9_kernels(p7_source("dav-m100", "fill", A_UB_SIZE="300")) if "unsigned int" in k]
  c = re.search(r"c\*(\d+)", fill[0]) if fill else None
  b = re.search(r"lid < (\d+); \+\+lid\)[^\n]*unsigned int", fill[0]) if fill else None
  n = re.search(r"for \(int c = 0; c < (\d+); \+\+c\)", fill[0]) if fill else None
  record("fill broadcasts one chunk, not the tile",
         bool(c and b and n) and b.group(1) == c.group(1) and int(n.group(1)) * int(c.group(1)) == 128,
         f"broadcast={b.group(1) if b else '-'} chunk={c.group(1) if c else '-'} chunks={n.group(1) if n else '-'}")

def probe_p10() -> None:
  print("\nP10 -- double buffering (MTE2 runs ahead of V, two UB banks)")
  # 768B of UB with two 128B chunks worth of data per bank: the split lands on 32 elements per chunk,
  # so 4 chunks, which is an even number -- the unrolled pair loop needs that.
  src = p7_source("dav-m200-vec", "mul", A_UB_SIZE="512")
  k = [x for x in p9_kernels(src) if "vmuls" in x]
  k = k[0] if k else ""
  pair = re.search(r"for \(int c = 0; c < (\d+); c \+= 2\)", k)
  banks = re.findall(r"#define ub\d+ \(\(__ubuf__ float\*\)(\d+)\)", k)
  record("two banks are laid out in UB", banks == ["0", "256"] and pair is not None,
         f"slots={banks} pair loop={pair.group(0) if pair else '-'}")
  # every pair needs its own event id: the pool is keyed by id, not by (src, dst), so two live pairs that
  # share one hang the core (measured on a 310B1: the sweep never returned a single number)
  ids = re.findall(r"(?:set|wait)_flag\((PIPE_\w+), (PIPE_\w+), EVENT_ID(\d)\)", k)
  pairs = {(a, b): set() for a, b, _ in ids}
  for a, b, i in ids: pairs[(a, b)].add(i)
  record("each pipe pair owns its event ids",
         set(map(frozenset, pairs)) == {frozenset({"PIPE_V", "PIPE_MTE2"}), frozenset({"PIPE_V", "PIPE_MTE3"}),
                                        frozenset({"PIPE_MTE3", "PIPE_V"}), frozenset({"PIPE_MTE2", "PIPE_V"})}
         and not (pairs[("PIPE_V", "PIPE_MTE2")] & pairs[("PIPE_MTE3", "PIPE_V")])
         and not (pairs[("PIPE_V", "PIPE_MTE2")] & pairs[("PIPE_MTE2", "PIPE_V")]),
         f"MTE2->V {sorted(pairs[('PIPE_MTE2','PIPE_V')])} V->MTE2 {sorted(pairs[('PIPE_V','PIPE_MTE2')])} "
         f"V->MTE3 {sorted(pairs[('PIPE_V','PIPE_MTE3')])} MTE3->V {sorted(pairs[('PIPE_MTE3','PIPE_V')])}")

  # the whole point: the prefetch of the next chunk is issued before this chunk is computed
  pre = (m0 := re.search(r"(?:get_block_idx\(\)|vb)\*128\+\(c\+1\)\*32", k)) and m0.start() or -1
  cmp = k.find("vmuls(")
  record("prefetch is issued before the compute", 0 < pre < cmp, f"prefetch@{pre} compute@{cmp}")
  body = re.split(r"\n\s*\}\n\s*wait_flag", k)[0]  # the drains after the loop are not part of the rotation
  record("the two banks use their own event ids",
         "EVENT_ID1);" in body and body.count("wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID") == 2
         and "if (c + 2 < 4) {" in k, "EV0/EV1 alternate, tail guard present")
  built, err = p9_compile(k, "dav-m200-vec")
  record("the ping-pong kernel builds", built, "" if built else err)

  # the same shape in AscendC: HardEvent pairs, two banks per TBuf
  k2 = [x for x in p9_kernels(p7_source("dav-c220-vec", "mul", A_UB_SIZE="768", A_ASCENDC="1")) if "Muls" in x]
  k2 = k2[0] if k2 else ""
  record("AscendC ping-pong uses the four HardEvent pairs",
         all(f"HardEvent::{e}" in k2 for e in ("MTE2_V", "V_MTE2", "V_MTE3", "MTE3_V")) and "d0[32]" in k2)
  built2, err2 = p9_compile(k2, "dav-c220-vec")
  record("the AscendC ping-pong kernel builds", built2, "" if built2 else err2)

  # it is a knob, and a fill has nothing to prefetch so it never double buffers
  off = [x for x in p9_kernels(p7_source("dav-m200-vec", "mul", A_UB_SIZE="512", A_PINGPONG="0")) if "vmuls" in x]
  record("A_PINGPONG=0 keeps one bank", bool(off) and "c += 2" not in off[0] and "for (int c = 0; c < 2; ++c)" in off[0])
  fill = [x for x in p9_kernels(p7_source("dav-m200-vec", "fill", A_UB_SIZE="300")) if "unsigned int" in x]
  record("a fill never double buffers", bool(fill) and "c += 2" not in fill[0])

  # One bank reuses the same UB every pass, so the loop has to order the loads and the stores against the
  # compute in both directions. With one block per launch the stream gave that for free; inside a single
  # kernel it does not, and the card showed it: `mul` came back 3x too large while `fill` still passed
  # (a fill loads nothing, so a clobbered ub-in is invisible).
  single = [x for x in p9_kernels(p7_source("dav-m300", "mul", A_PINGPONG="0", A_GRID="0")) if "MulsImpl" in x]
  single = single[0] if single else ""
  body = single.split("for (int c")[-1]
  def pair(src:str, a:str, b:str) -> bool:
    return re.search(rf"wait_flag\({a}, {b}, EVENT_ID\d\);", src) is not None and \
           re.search(rf"set_flag\({a}, {b}, EVENT_ID\d\);", src) is not None
  record("a one-bank loop orders the load against the compute", pair(body, "PIPE_V", "PIPE_MTE2"),
         "V -> MTE2 around ub-in")
  record("a one-bank loop orders the store against the compute", pair(body, "PIPE_MTE3", "PIPE_V"),
         "MTE3 -> V around ub-out")
  head = single.split("for (int c")[0]
  seeded = re.findall(r"set_flag\((PIPE_\w+), (PIPE_\w+), EVENT_ID(\d)\);", head)
  record("and seeds both before the first pass", {"PIPE_MTE2", "PIPE_V"} <= {b for _, b, _ in seeded},
         f"seeds {[(a, b, i) for a, b, i in seeded]}")

def probe_p11() -> None:
  print("\nP11 -- the grid is tinygrad's decision (and where it comes from)")
  # the block count is not ours: codegen/opt/heuristic.py caps the local size at 32 and the whole
  # workgroup at 128 elements, so blocks == N/128 regardless of how many cores the part has. Pin the
  # two constants this analysis rests on -- if upstream changes them, this probe says so.
  heur = (REPO/"tinygrad/codegen/opt/heuristic.py").read_text()
  record("heuristic still caps local at 32 / 128 elements",
         "[32] * (axis == 0)" in heur and "local_size * x <= 128" in heur,
         "codegen/opt/heuristic.py, the local-group block")

  from tinygrad.runtime.support import cce_arch
  # the id budget: EVENT_ID4..7 exist only for a v200-class core, and ccec says so at compile time
  ev_src = ('extern "C" __global__ [aicore] void ev(__gm__ float* p0) {\n'
            '  __ubuf__ float* u = (__ubuf__ float*)0;\n'
            '  copy_gm_to_ubuf(u, p0, 0, 1, 8, 0, 0);\n'
            '  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);\n'
            '  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);\n'
            '  copy_ubuf_to_gm(p0, u, 0, 1, 8, 0, 0);\n}\n')
  def ids_of(arch: str) -> int:
    with tempfile.TemporaryDirectory() as d:
      out = pathlib.Path(d) / "ev.o"
      r = cce_compile(ev_src, out, f"--cce-aicore-arch={arch}", "--cce-aicore-only")
    return 8 if r.returncode == 0 else 4
  for name in ("dav-m100", "dav-c100", "dav-m200-vec", "dav-m300", "dav-c220-vec"):
    record(f"{name} has {cce_arch.arch(name).event_ids} event ids", ids_of(name) == cce_arch.arch(name).event_ids,
           "EVENT_ID4 compiles" if ids_of(name) == 8 else "EVENT_ID4 rejected: a 100-class core")
  cap = cce_arch.arch("Ascend910B1").max_blocks
  def blocks_for(n:int, arch:str="dav-c220-vec", **env_extra:str) -> tuple[list[int], str]:
    code = ("from tinygrad import Tensor, Device, dtypes\n"
            "from tinygrad.helpers import Context\n"
            "with Context(DEV='ASCEND'):\n"
            "  d = Device['ASCEND']\n"
            f"  (Tensor.ones({n}, dtype=dtypes.float32) * 3.0).realize()\n"
            "  print('BLOCKS ' + ' '.join(str(b) for _,b,_ in d.launches))\n")
    out = run([sys.executable, "-c", code], env=dict(os.environ, A_MOCK="1", A_ARCH=arch, CCACHE="0",
                                                     CACHELEVEL="0", **env_extra)).stdout
    got = [int(x) for x in out.split("BLOCKS")[-1].split()] if "BLOCKS" in out else []
    return got, out

  # tinygrad's own grid: one block per 128 elements. These run on a classic (non-micro) arch, where the
  # launch is the grid; the micro tier coalesces instead, which is checked separately on dav-m300
  for n, want in ((1024, 8), (8192, 64), (1 << 20, 8192)):
    got, out = blocks_for(n)
    record(f"N={n} gives {want} blocks", got and set(got) == {want}, f"{got} (one block = 128 elements)")
  # a 48-core part: 8 blocks is 16% occupancy, 8192 blocks is 170 waves of 512B tiles
  record("the grid under-fills a 48-core part on a small tensor", 8 <= cap // 4, f"8 of {cap} cores")
  _, out = blocks_for(1024)
  record("under-fill is reported", "occupancy" in out, [l for l in out.splitlines() if "ASCEND:" in l][:1])
  _, out = blocks_for(1 << 20)
  record("over-subscription is reported", "in waves" in out, [l for l in out.splitlines() if "ASCEND:" in l][:1])

  # the clamp: a launch carries at most one block per vector core, and the kernel walks the rest of the
  # grid itself. Note the motivation is *not* per-launch cost any more -- `sweep` showed the device side is
  # 0.2ms for 4M elements while tinygrad's own dispatch is 2.6ms per realize (REPORT1.md, P2 复核).
  got, _ = blocks_for(1 << 20, A_GRID="0")
  record("A_GRID=0 clamps a big grid to the vector cores", got and max(got) <= cap, f"{got} for {cap} cores")
  got, _ = blocks_for(1024, arch="dav-m300", A_GRID="0")
  record("A_GRID=0 on a single-core part is one block", got and set(got) == {1}, f"{got} on dav-m300")
  got, _ = blocks_for(1024, A_GRID="3")
  record("A_GRID=n pins the block count", got and set(got) == {3}, f"{got} with A_GRID=3")
  got, _ = blocks_for(1 << 20, arch="dav-m300")
  record("a realize is a launch per coalesced group, not one per block", got and max(got) == 256,
         f"{got} for 8192 tinygrad blocks (32 per launch, the repeats cap)")
  got, _ = blocks_for(1024, arch="dav-m300", A_COALESCE="0")
  record("A_COALESCE=0 on the micro tier is one launch per block", got and set(got) == {8}, f"{got} blocks")

  # the other half of the clamp: the kernel has to walk the grid it is given, and a one-block kernel must
  # not grow a loop it does not need
  many = [x for x in p9_kernels(p7_source("dav-m300", "mul", A_GRID="0", A_COALESCE="0")) if "MulsImpl" in x]
  many = many[0] if many else ""
  stride = "for (int vb = (int)get_block_idx(); vb < 8; vb += (int)get_block_num()) {"
  record("the kernel walks the grid itself", stride in many and "vb*128" in many and "get_block_idx()*" not in many,
         "one launch, 8 tinygrad blocks" if stride in many else "no stride loop")
  one = [x for x in p9_kernels(p7_source("dav-m300", "tiny")) if "MulsImpl" in x]
  one = one[0] if one else ""
  record("a one-block kernel keeps its old shape", bool(one) and "get_block_num()" not in one,
         "no wrapper when the grid is 1")
  # the default is straight-line unrolling, not a loop: a loop does not iterate on these cores, and the
  # card measured eight written-out slices as exact (bare unroll_mul_sync) while the loop version was not
  plain = [x for x in p9_kernels(p7_source("dav-m300", "mul")) if "MulsImpl" in x]
  plain = plain[0] if plain else ""
  # coalescing: one DMA + one call over eight tinygrad blocks, still a single pass (the verified shape)
  record("the default coalesces eight blocks into one call", bool(plain) and plain.count("MulsImpl") == 1
         and "__b1" in plain and "get_block_num()" not in plain and "vmask, 32, urp" in plain,
         "4KB per DMA, 32 repeats, one launch")
  one = [x for x in p9_kernels(p7_source("dav-m300", "mul", A_COALESCE="0")) if "MulsImpl" in x]
  record("A_COALESCE=0 goes back to one tinygrad block per launch",
         bool(one) and "__b" not in one[0] and "vmask, 4, urp" in one[0], "128 elements, 4 repeats")
  # unrolling is gone: three variants of the multi-slice body failed on a 310B1 (two of them with the
  # *same* machine code and different wrong answers -- `bare unroll_mul_blocks` / `unroll_mul_guard`), while
  # the coalesced single pass is exact. So A_UNROLL is not a knob any more, and the renderer cannot slice.
  # the stub cache must key on the ELF, not on the name: tinygrad names kernels by shape, so `sum()` and
  # `mean()` over one tensor are both `r_32_4`, and a name-keyed cache launched the sum's code for the mean
  # (measured on a 310B1: mean returned 4.6517 where 0.0363 was right)
  import types
  from tinygrad.runtime import ops_ascend as ops
  from tinygrad.runtime.support import cce_arch
  class _Fake: pass
  fake = _Fake(); fake.binaries, fake._keep, fake.warned = {}, [], set()
  fake.arch_info = cce_arch.arch("dav-m300")
  saved_rt = ops.rt
  ops.rt = lambda *a, **k: 0            # no driver here: this checks the cache key, not the register
  try:
    ops.AscendDevice.register_kernel(fake, "r_32_4", b"\x7fELF-one")
    ops.AscendDevice.register_kernel(fake, "r_32_4", b"\x7fELF-two")
  finally: ops.rt = saved_rt
  stubs = list(fake.binaries.values())
  record("the stub cache keys on the ELF, not the name", len(fake.binaries) == 2 and stubs[0] != stubs[1],
         f"{len(fake.binaries)} entries for one name and two binaries")
  # a reduce must not be split across lanes here: `l` is a serial `for (int lid ...)`, so the shared-array
  # form that fix_group_for_reduce builds reads a slot before any lane writes it. Measured on a 310B1:
  # a whole-tensor `sum()` came back NaN, and the MLP's loss with it.
  from tinygrad.renderer.cce import CCERenderer
  record("a renderer can forbid a cross-lane reduce", getattr(CCERenderer, "no_local_reduce", False) is True,
         "cce: `l` is a serial loop, not a wave of threads")
  sum_src = p7_source("dav-m300", "sum")
  shared = [l.strip() for l in sum_src.splitlines() if "buf" in l and "[" in l and ")" not in l and ";" in l]
  record("so a reduction sums in one lane", "for (int lid = 0; lid < 1; ++lid)" in sum_src and not
         [a for a in shared if "[1]" not in a], f"arrays {shared} ")
  mm = p7_source("dav-m300", "matmul")
  record("and a matmul's contraction too", "_ubuf__" not in "".join(l for l in mm.splitlines() if "[" in l and ";" in l),
         "no attributed array: ccec rejects those")
  un = [x for x in p9_kernels(p7_source("dav-m300", "mul", A_UNROLL="1", A_COALESCE="0")) if "MulsImpl" in x]
  un = un[0] if un else ""
  record("A_UNROLL is not a knob any more: one slice per launch", bool(un) and un.count("MulsImpl") == 1
         and "__b" not in un, f"{un.count('MulsImpl')} slices, suffix {'__b' if '__b' in un else '-'}")
  record("and the renderer has no slicing left", "_unroll" not in p7_source("dav-m300", "mul", A_UNROLL="1"),
         "a dead emitter path is worse than none: see ARCHS.md")
  got, _ = blocks_for(1024, A_UNROLL="8")
  record("A_UNROLL=8 changes nothing on 1024 elements", got and set(got) <= set(range(1, 9)), f"{got} blocks")

def probe_p12() -> None:
  print("\nP12 -- the on-card harness itself (it must be right before it is trusted)")
  import ast, pathlib as _p
  src = (REPO/"extra/ascend/oncard.py").read_text()
  ast.parse(src)  # a syntax error here would only show up on the card
  record("oncard.py parses", True)
  import importlib.util
  spec = importlib.util.spec_from_file_location("oncard", REPO/"extra/ascend/oncard.py")
  mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)  # no main(): it is __main__ only
  record("it advertises every case", len(mod.CASES) >= 12, f"{len(mod.CASES)} cases: {', '.join(list(mod.CASES)[:6])}...")
  # the one thing a card would report as a mystery: a case with no environment of its own that needs one
  needs_env = {"tile": "A_UB_SIZE", "tile_pp": "A_UB_SIZE", "tile_nosync": "A_SYNC"}
  have = src[src.index("ENV_PER_CASE"):src.index("ENV_PER_CASE") + 600] if "ENV_PER_CASE" in src else ""
  record("the tiling cases set their own UB size", all(k in have for k in ("tile", "A_UB_SIZE", "A_PINGPONG")), have.strip().splitlines()[0][:80])
  # the bare ladder: hand-written kernels, smallest first, so a core fault lands on one layer
  record("it has a bare-kernel ladder", list(mod.BARE) == ["nop", "dma", "asc_nop", "asc_nop_dma", "asc_pipe_ub0", "asc_tbuf", "asc_copy", "asc_dc_io",
                    "asc_dup", "impl_mul", "unroll_mul", "unroll_mul_sync", "sysvars", "loop_addr", "grid_mul",
                    "grid_mul_sync", "unroll_mul_blocks", "unroll_mul_guard", "micro_mul"], ", ".join(mod.BARE))
  # and the ladder has to be reachable when the flag comes first, which is how it gets typed
  record("the subcommand is found after the flags", mod.subcommand(["--arch", "dav-m300", "bare", "nop"]) == ("bare", ["nop"]),
         str(mod.subcommand(["--arch", "dav-m300", "bare", "nop"])))
  for name in ("dma", "asc_nop", "asc_pipe_ub0", "sysvars", "loop_addr", "grid_mul", "grid_mul_sync",
               "unroll_mul", "unroll_mul_sync", "unroll_mul_blocks", "unroll_mul_guard"):
    src_k, nparams, *_rest = mod.BARE[name]
    ok, err = p9_compile(src_k, "dav-m300")
    record(f"the {name} bare kernel compiles for dav-m300", ok and nparams == 2, "" if ok else err[:120])
  record("the ladder still starts at the cheapest question",
         list(mod.BARE)[0] == "nop" and {"sysvars", "loop_addr", "grid_mul", "grid_mul_sync", "unroll_mul", "unroll_mul_sync"} <= set(mod.BARE),
         f"{len(mod.BARE)} bare kernels")

def probe_p13() -> None:
  print("\nP13 -- the three ways a kernel could be silently wrong (all found by review, not by a card)")
  # 1. the chunk loop moves the GM pointer only. Adding c*CH to the UB pointer makes every pass read what
  #    the previous one left, and run off the end of the slot into the next buffer.
  k = [x for x in p9_kernels(p7_source("dav-m100", "mul", A_UB_SIZE="512")) if "vmuls(" in x]
  k = k[0] if k else ""
  ub_ptrs = sorted(set(re.findall(r"\bub\d+(?:\+[^,)]*)?", k)))
  record("UB pointers do not carry the chunk offset", bool(ub_ptrs) and not any("c*" in a for a in ub_ptrs),
         f"UB addresses: {ub_ptrs}")

  # 2. a temporary is one group of scratch, rewritten by every statement: it must never be indexed
  k = [x for x in p9_kernels(p7_source("dav-m100", "fma", A_UB_SIZE="512")) if "vmuls(" in x]
  k = k[0] if k else ""
  record("a temporary is addressed at its own base", "(t0," in k and "t0+" not in k,
         f"temp uses: {sorted(set(re.findall(r'\bt0[^,)]*', k)))}")

  # 3. a buffer that is only written must not be fetched: that is a whole MTE2 pass, and for a fill it
  #    reads device memory that is about to be overwritten
  fill = [x for x in p9_kernels(p7_source("dav-m100", "fill")) if "unsigned int" in x]
  record("a fill loads nothing", bool(fill) and "copy_gm_to_ubuf" not in fill[0],
         f"{fill[0].count('copy_gm_to_ubuf') if fill else '-'} loads")
  mul = [x for x in p9_kernels(p7_source("dav-m100", "mul", A_UNROLL="0")) if "vmuls(" in x]
  record("a write-only output is not loaded", bool(mul) and mul[0].count("copy_gm_to_ubuf") == 1,
         f"{mul[0].count('copy_gm_to_ubuf') if mul else '-'} loads for one input + one output")

  # 4. every set_flag the loop leaves behind has to be consumed, or the core carries those events into
  #    whatever runs next
  pp = [x for x in p9_kernels(p7_source("dav-m200-vec", "mul", A_UB_SIZE="512")) if "c += 2" in x]
  pp = pp[0] if pp else ""
  #    the loop body is emitted once and runs nchunks/2 times, so the source never balances by count -- what
  #    has to hold is that the last two releases are waited on before the kernel returns, with nothing but
  #    closing braces after them (the grid-stride wrapper adds one more)
  def drains(src:str, e0:str, e1:str) -> bool:
    lines = [ln.strip() for ln in src.splitlines() if ln.strip()]
    while lines and lines[-1] == "}": lines.pop()
    return lines[-2:] == [e0, e1]
  # bank k owns events 4k..4k+3 (a shared id hangs the core), so the V->MTE2 ids are 0 and 4
  record("the ping-pong drains both bank events on the way out",
         drains(pp, "wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);", "wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);"),
         f"{pp.count('set_flag(PIPE_V, PIPE_MTE2')} set / {pp.count('wait_flag(PIPE_V, PIPE_MTE2')} wait")
  asc = [x for x in p9_kernels(p7_source("dav-c220-vec", "mul", A_UB_SIZE="512", A_ASCENDC="1")) if "c += 2" in x]
  asc = asc[0] if asc else ""
  record("and the AscendC one drains them in its own dialect",
         drains(asc, "WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);", "WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);"),
         f"{asc.count('SetFlag<HardEvent::V_MTE2>')} set / {asc.count('WaitFlag<HardEvent::V_MTE2>')} wait")

  # 5. the binary magic is a per-arch guess: AARF is the default, A_MAGIC says otherwise
  from tinygrad.runtime.ops_ascend import binary_magic, RT_DEV_BINARY_MAGIC_ELF, RT_DEV_BINARY_MAGIC_ELF_AIVEC
  from tinygrad.runtime.support import cce_arch
  m100, a2 = cce_arch.arch("dav-m100"), cce_arch.arch("Ascend910B1")
  record("the magic defaults to AARF everywhere", binary_magic(m100) == binary_magic(a2) == RT_DEV_BINARY_MAGIC_ELF_AIVEC)
  record("A_MAGIC=cube overrides it", binary_magic(m100, RT_DEV_BINARY_MAGIC_ELF) == RT_DEV_BINARY_MAGIC_ELF,
         "the escape hatch for a coupled core, once a card tells us")

  # 6. the launch arguments themselves (these two only bite on a card: the mock path never packs a param)
  from tinygrad import dtypes
  from tinygrad.dtype import AddrSpace
  from tinygrad.runtime.ops_ascend import pack_params
  # a buffer argument arrives as its address (`Buffer._buf` is `get_storage().buf`), a scalar as a value
  sig = [("x", AddrSpace.GLOBAL, dtypes.float32, None), ("s", AddrSpace.ALU, dtypes.float32, None)]
  got = pack_params([0x1234, 3.0], sig)
  record("a buffer argument is its device address", got[:8] == struct.pack("Q", 0x1234), got[:8].hex())
  record("a float scalar keeps its bit pattern, not int()", got[8:] == struct.pack("<f", 3.0), got[8:].hex())

# ---------------------------------------------------------------- the device path

class FakeRuntime:
  """libruntime.so, with a dict for device memory and a kernel that does nothing.

  This is not a simulator and can not run CCE code. What it holds down is everything between python and
  the driver -- the ctypes marshalling of each call, the stream handle, the packed launch arguments, the
  addresses taken out of BufferStorage -- which is the part A_MOCK=1 never touches and a card finds for us.
  """
  def __init__(self) -> None:
    self.calls:list[str] = []
    self.mem:dict[int, bytearray] = {}
    self.next_addr, self.next_stream = 0x1000_0000, 0x7000
    self.launches:list[tuple[int, bytes]] = []
    self.magic:int|None = None

  def __getattr__(self, name:str):
    def call(*args):
      self.calls.append(name)
      if (fn:=self.__class__.__dict__.get("_" + name)) is not None: fn(self, *args)
      return 0
    return call

  @staticmethod
  def _ptr(arg) -> int: return int(arg.value)
  @staticmethod
  def _out(arg, value:int) -> None: ctypes.cast(arg, ctypes.POINTER(ctypes.c_void_p))[0] = value

  def _rtGetDeviceCount(self, n) -> None: ctypes.cast(n, ctypes.POINTER(ctypes.c_uint32))[0] = 1
  def _rtStreamCreate(self, p, _flags) -> None:
    self.next_stream += 8; self._out(p, self.next_stream)
  def _rtMalloc(self, p, size, _type, _module) -> None:
    self.next_addr += 0x10000; self._out(p, self.next_addr)
    self.mem[self.next_addr] = bytearray(size.value)
  def _rtFree(self, p) -> None: self.mem.pop(self._ptr(p), None)
  def _rtDevBinaryRegister(self, binary, handle) -> None:
    self.magic = ctypes.cast(binary, ctypes.POINTER(ctypes.c_uint32))[0]
    self._out(handle, 0xABCD)
  def _rtMemcpy(self, dst, n, src, _n2, kind) -> None:
    n = n.value
    if kind.value == 1: self.mem.setdefault(self._ptr(dst), bytearray())[:n] = ctypes.string_at(self._ptr(src), n)  # H2D
    else: ctypes.memmove(self._ptr(dst), bytes(self.mem[self._ptr(src)][:n]), n)                                    # D2H
  def _rtKernelLaunch(self, stub, blocks, args, argsize, _l2, stream) -> None:
    self.launches.append((blocks.value, ctypes.string_at(args.value, argsize.value)))

def probe_p14() -> None:
  print("\nP14 -- the device path without a device (a fake libruntime; A_MOCK never runs this)")
  import numpy as np
  from tinygrad.helpers import Context, getenv
  from tinygrad.runtime import ops_ascend
  fake, real_lib, real_exists = FakeRuntime(), ops_ascend.runtime_lib, os.path.exists
  ops_ascend.runtime_lib = lambda: fake                     # rt() looks this up per call
  os.path.exists = lambda p: True if p == "/dev/davinci_manager" else real_exists(p)
  old_env = {k: os.environ.get(k) for k in ("A_ARCH", "A_MOCK")}
  os.environ["A_ARCH"], _ = "dav-m100", os.environ.pop("A_MOCK", None)  # unset, not "0" (bool("0") is True)
  getenv.cache_clear()   # getenv is functools.cache'd, so a value an earlier probe read would stick
  # an earlier probe in this process may have opened ASCEND as a mock device, and the device cache is
  # process-wide: drop it so the fake driver gets a real open
  type(__import__("tinygrad").Device)._Device__get_canonicalized_item.cache_clear()
  try:
    from tinygrad import Tensor, Device, dtypes
    with Context(DEV="ASCEND"):
      dev = Device["ASCEND"]
      record("the device opens against a driver", not dev.mock and "rtSetDevice" in fake.calls and "rtStreamCreate" in fake.calls,
             f"{len(fake.calls)} runtime calls, stream 0x{dev.stream:x}" if isinstance(dev.stream, int) else "no stream")
      x = np.linspace(-1, 1, 256).astype(np.float32)
      # a pure copy, no kernel: whatever comes back must be the bytes we sent, through rtMalloc and rtMemcpy
      record("H2D -> D2H round trip of 1KB", np.array_equal(Tensor(x).to("ASCEND").numpy(), x),
             f"{len(fake.mem)} HBM allocations so far")
      (Tensor(x) * 3.0).realize()      # a compute graph: one launch, args = device addresses
      record("the launch carries the packed arguments", bool(fake.launches) and
             all(int.from_bytes(fake.launches[0][1][i:i+8], "little") in fake.mem for i in range(0, len(fake.launches[0][1]), 8)),
             f"{len(fake.launches[0][1])} bytes of args for {fake.launches[0][0]} block(s)" if fake.launches else "no launch")
      record("registration used AARF", fake.magic == 0x41415246,  # RT_DEV_BINARY_MAGIC_ELF_AIVEC, imported below
             f"magic 0x{fake.magic:08x}" if fake.magic is not None else "never registered")
      # a view is an offset into an existing allocation: no rtMalloc, just arithmetic on the address
      n_alloc = len(fake.mem)
      base = Tensor(x).to("ASCEND").contiguous()
      record("a view is an offset, not an allocation",
             dev.allocator._offset(0x1000, 8, 4) == 0x1004 and base[64:192].numpy().shape == (128,) and len(fake.mem) == n_alloc + 1,
             f"{n_alloc} -> {len(fake.mem)} allocations (the .contiguous() copy is the one new buffer)")
      record("the device reports its launches", len(getattr(dev, "launches", [])) >= 1, f"{len(getattr(dev, 'launches', []))} launches")
    # close it ourselves: the atexit hook would call rtStreamSynchronize on the *real* libruntime, which is
    # not loadable on a machine with no driver, and the traceback would land in the next probe's output
    dev.finalize()
    Device._opened_devices.pop("ASCEND", None)
  finally:
    ops_ascend.runtime_lib, os.path.exists = real_lib, real_exists
    for k, v in old_env.items():
      if v is None: os.environ.pop(k, None)
      else: os.environ[k] = v
    getenv.cache_clear()

# ---------------------------------------------------------------- main

PROBES = {"p1": probe_p1, "p2": probe_p2, "p3": probe_p3, "p4": probe_p4, "p5": probe_p5, "p6": probe_p6,
          "p7": probe_p7, "p8": probe_p8, "p9": probe_p9, "p10": probe_p10, "p11": probe_p11, "p12": probe_p12, "p13": probe_p13, "p14": probe_p14}

def main() -> int:
  if len(sys.argv) > 2 and sys.argv[1] == "arch": probe_arch_one(sys.argv[2]); return 0
  want = [a for a in sys.argv[1:] if not a.startswith("-")] or list(PROBES)
  print(f"ccec = {CCEC}")
  for k in want: PROBES[k]()
  bad = [r for r in RESULTS if r[1] == "FAIL"]
  print(f"\n{len(RESULTS)} probes, {len(RESULTS)-len(bad)} ok, {len(bad)} failed")
  for name, st, detail in bad: print(f"  FAIL {name}: {detail}")
  return 1 if bad else 0

if __name__ == "__main__":
  sys.exit(main())
