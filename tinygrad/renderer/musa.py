from __future__ import annotations
from tinygrad.dtype import dtypes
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

  def render_kernel(self, function_name, kernel, bufs, uops, prefix=None):
    src = super().render_kernel(function_name, kernel, bufs, uops, prefix)
    return (src.replace("#include <cuda_fp16.h>", "#include <musa_fp16.h>")
               .replace("#include <cuda_bf16.h>", "#include <musa_bf16.h>")
               .replace("#include <cuda_fp8.h>", "#include <musa_fp8.h>"))
