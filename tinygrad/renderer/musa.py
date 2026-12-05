from __future__ import annotations
from tinygrad.dtype import dtypes, AddrSpace, DType
from tinygrad.renderer import Renderer, Target
from tinygrad.renderer.cstyle import CUDARenderer
from tinygrad.runtime.support.compiler_musa import MTRTCCompiler

class MUSARenderer(CUDARenderer):
  """MTGPU kernels are CUDA C compiled by the MUSA LLVM (mtrtc) toolchain."""
  type_map = {**CUDARenderer.type_map, dtypes.bf16: "__mt_bfloat16",
              dtypes.fp8e4m3: "__mt_fp8_e4m3", dtypes.fp8e5m2: "__mt_fp8_e5m2"}

  def __init__(self, target:Target):
    Renderer.__init__(self, target)
    self.compiler = MTRTCCompiler(target.arch)
    # mtrtc/LLVM currently cannot select the MUSA ffmma intrinsic on MTT S4000 (mp_22),
    # so keep the tensor-core path disabled until the toolchain supports it.
    self.tensor_cores = []

  def supported_dtypes(self):
    return {d for d in Renderer.supported_dtypes(self) if d not in dtypes.fp8s}

  def render_wmma(self, name:str, dims:tuple[int,int,int], dtype_in:DType, dtype_out:DType, upcast_sizes:tuple[int,...]) -> str:
    N, M, K = dims
    a_ty, b_ty, c_ty = (self._render_dtype(dt, sz, AddrSpace.REG) for dt, sz in zip((dtype_in, dtype_in, dtype_out), upcast_sizes))
    in_ty, out_ty = self.render_dtype(dtype_in), self.render_dtype(dtype_out)
    args = ', '.join(f'fc.x[{i}]' for i in range(upcast_sizes[2]))
    return f"""__device__ {c_ty} __{name}({a_ty} a, {b_ty} b, {c_ty} c){{
  mtmusa::wmma::fragment<mtmusa::wmma::matrix_a, {M}, {N}, {K}, {in_ty}, mtmusa::wmma::row_major> fa;
  mtmusa::wmma::fragment<mtmusa::wmma::matrix_b, {M}, {N}, {K}, {in_ty}, mtmusa::wmma::row_major> fb;
  mtmusa::wmma::fragment<mtmusa::wmma::accumulator, {M}, {N}, {K}, {out_ty}> fc;
#pragma unroll
  for (int i=0; i<{upcast_sizes[0]}; i++) fa.x[i] = reinterpret_cast<{in_ty}*>(&a)[i];
#pragma unroll
  for (int i=0; i<{upcast_sizes[1]}; i++) fb.x[i] = reinterpret_cast<{in_ty}*>(&b)[i];
#pragma unroll
  for (int i=0; i<{upcast_sizes[2]}; i++) fc.x[i] = reinterpret_cast<{out_ty}*>(&c)[i];
  mtmusa::wmma::mma_sync(fc, fa, fb, fc, false);
  return make_{c_ty}({args});
}}"""

  def render_kernel(self, function_name, kernel, bufs, uops, prefix=None):
    src = super().render_kernel(function_name, kernel, bufs, uops, prefix=["#include <mma.h>"])
    return (src.replace("#include <cuda_fp16.h>", "#include <musa_fp16.h>")
               .replace("#include <cuda_bf16.h>", "#include <musa_bf16.h>")
               .replace("#include <cuda_fp8.h>", "#include <musa_fp8.h>"))
