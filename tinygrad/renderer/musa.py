from __future__ import annotations
from tinygrad.dtype import dtypes
from tinygrad.renderer import Renderer, Target
from tinygrad.renderer.cstyle import CUDARenderer
from tinygrad.runtime.support.compiler_musa import MTRTCCompiler

class MUSARenderer(CUDARenderer):
  """MTGPU kernels are CUDA C compiled by the MUSA LLVM (mtrtc) toolchain."""
  def __init__(self, target:Target):
    Renderer.__init__(self, target)
    self.compiler = MTRTCCompiler(target.arch)
    # no tensor core lowering yet: the MUSA MMA builtins are not the CUDA mma.sync asm
    self.tensor_cores = []

  def supported_dtypes(self):
    # first support is float/int; half/bf16/fp8 need the MUSA-specific headers and MMA paths
    return {d for d in Renderer.supported_dtypes(self) if d not in (dtypes.half, dtypes.bfloat16, *dtypes.fp8s)}
