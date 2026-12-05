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
    # no tensor core lowering yet: the MUSA MMA builtins are not the CUDA mma.sync asm
    self.tensor_cores = []

  def render_kernel(self, function_name, kernel, bufs, uops, prefix=None):
    src = super().render_kernel(function_name, kernel, bufs, uops, prefix)
    return (src.replace("#include <cuda_fp16.h>", "#include <musa_fp16.h>")
               .replace("#include <cuda_bf16.h>", "#include <musa_bf16.h>")
               .replace("#include <cuda_fp8.h>", "#include <musa_fp8.h>"))
