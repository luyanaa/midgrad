from __future__ import annotations
import ctypes, struct, threading, time, os
from dataclasses import dataclass
from tinygrad.device import Allocator, BufferStorage, BufferSpec, Compiled, Program
from tinygrad.dtype import AddrSpace, dtypes
from tinygrad.helpers import DEBUG
from tinygrad.renderer import TinyELF
from tinygrad.renderer.gl import GLComputeRenderer, GLImageRenderer, GLTexelRenderer, GLFloatRenderer
from tinygrad.runtime.support.c import DLL

# EGL
EGL_PLATFORM_SURFACELESS_MESA, EGL_DEFAULT_DISPLAY = 0x31DD, 0
EGL_OPENGL_API, EGL_OPENGL_BIT = 0x30A2, 0x8
EGL_SURFACE_TYPE, EGL_PBUFFER_BIT, EGL_RENDERABLE_TYPE, EGL_NONE = 0x3033, 0x1, 0x3040, 0x3038
EGL_CONTEXT_MAJOR_VERSION, EGL_CONTEXT_MINOR_VERSION, EGL_CONTEXT_OPENGL_PROFILE_MASK = 0x3098, 0x30FB, 0x30FD
EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT = 0x1

# GL constants
GL_VENDOR, GL_RENDERER, GL_VERSION, GL_EXTENSIONS, GL_SHADING_LANGUAGE_VERSION = 0x1F00, 0x1F01, 0x1F02, 0x1F03, 0x8B8C
GL_MAJOR_VERSION, GL_MINOR_VERSION, GL_NUM_EXTENSIONS = 0x821B, 0x821C, 0x821D
GL_TRUE, GL_FALSE = 1, 0
GL_COMPUTE_SHADER, GL_VERTEX_SHADER, GL_FRAGMENT_SHADER = 0x91B9, 0x8B31, 0x8B30
GL_COMPILE_STATUS, GL_LINK_STATUS = 0x8B81, 0x8B82
GL_READ_WRITE, GL_R32UI = 0x88BA, 0x8236
GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_TEXTURE_MAG_FILTER, GL_NEAREST = 0x0DE1, 0x2801, 0x2800, 0x2600
GL_TEXTURE0, GL_RED, GL_RED_INTEGER, GL_RGBA, GL_RGBA32F_ARB, GL_UNSIGNED_INT, GL_UNSIGNED_BYTE, GL_FLOAT, GL_R8 = 0x84C0, 0x1903, 0x8D94, 0x1908, 0x8814, 0x1405, 0x1401, 0x1406, 0x8229
GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_FRAMEBUFFER_COMPLETE = 0x8D40, 0x8CE0, 0x8CD5
GL_SHADER_STORAGE_BUFFER, GL_DYNAMIC_DRAW = 0x90D2, 0x88E8
GL_TRIANGLES, GL_QUADS = 0x0004, 0x0007
GL_UNPACK_ALIGNMENT, GL_PACK_ALIGNMENT = 0x0CF5, 0x0D05
GL_DEPTH_TEST, GL_BLEND, GL_CULL_FACE = 0x0B71, 0x0BE2, 0x0B44
GL_ALL_BARRIER_BITS = 0xFFFFFFFF
GL_MAX_COMPUTE_WORK_GROUP_COUNT, GL_MAX_COMPUTE_WORK_GROUP_SIZE = 0x91BE, 0x91BF
GL_MAX_COMPUTE_WORK_GROUP_INVOCATIONS, GL_MAX_COMPUTE_SHARED_MEMORY_SIZE = 0x90EB, 0x8262
GL_MAX_SHADER_STORAGE_BLOCK_SIZE, GL_MAX_TEXTURE_SIZE, GL_MAX_IMAGE_UNITS = 0x90DE, 0x0D33, 0x8F38

# GLFW
GLFW_FALSE, GLFW_TRUE = 0, 1
GLFW_VISIBLE, GLFW_CONTEXT_VERSION_MAJOR, GLFW_CONTEXT_VERSION_MINOR = 0x00020004, 0x00022002, 0x00022003
GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE, GLFW_OPENGL_FORWARD_COMPAT = 0x00022008, 0x00032001, 0x00022006

def _load_lib(name:str):
  path = DLL.findlib(name, [name])
  if path is None: return None
  try: return ctypes.CDLL(path)
  except OSError: return None

class GLContext:
  def _init_glfw(self, forced:str):
    g = self.glfw = _load_lib("glfw")
    if g is None: raise RuntimeError("libEGL and libglfw are both missing")
    g.glfwInit.restype = ctypes.c_int
    g.glfwWindowHint.argtypes = [ctypes.c_int, ctypes.c_int]
    g.glfwCreateWindow.restype = ctypes.c_void_p
    g.glfwCreateWindow.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_char_p, ctypes.c_void_p, ctypes.c_void_p]
    g.glfwMakeContextCurrent.argtypes = [ctypes.c_void_p]
    g.glfwGetProcAddress.restype = ctypes.c_void_p
    g.glfwGetProcAddress.argtypes = [ctypes.c_char_p]
    g.glfwDestroyWindow.argtypes = [ctypes.c_void_p]
    g.glfwTerminate.restype = None
    if not g.glfwInit(): raise RuntimeError("glfwInit failed")
    if forced == "compute": versions = [(4,6),(4,5),(4,4),(4,3)]
    elif forced == "image": versions = [(4,6),(4,5),(4,4),(4,3),(4,2)]
    elif forced == "texel": versions = [(4,6),(4,5),(4,4),(4,3),(4,2),(3,3)]
    elif forced == "float": versions = [(2,1)]
    else: versions = [(4,6),(4,5),(4,4),(4,3),(4,2),(3,3),(3,2),(3,1),(3,0),(2,1)]
    self.window = None
    for major, minor in versions:
      g.glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE)
      g.glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, major); g.glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, minor)
      if (major, minor) >= (3, 2):
        g.glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE)
        g.glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT, GLFW_TRUE)
      if (win := g.glfwCreateWindow(1, 1, b"tinygrad", None, None)):
        g.glfwMakeContextCurrent(win); self.window, self.requested = win, (major, minor); break
    if self.window is None: raise RuntimeError("could not create a GLFW OpenGL context")
    self.egl_lib, self.dpy, self.ctx = None, None, self.window
    self.proc = g.glfwGetProcAddress

  def __init__(self):
    self.lock, self.current_tid = threading.Lock(), None
    self.tex_width = int(os.environ.get("GL_TEX_WIDTH", 1024))
    forced = os.environ.get("GL_TIER", "").lower()
    e = self.egl_lib = _load_lib("EGL")
    if e is None:
      self._init_glfw(forced)
    else:
      e.eglGetProcAddress.restype, e.eglGetProcAddress.argtypes = ctypes.c_void_p, [ctypes.c_char_p]
      e.eglGetPlatformDisplay.restype = ctypes.c_void_p
      e.eglGetPlatformDisplay.argtypes = [ctypes.c_uint, ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]
      e.eglGetDisplay.restype, e.eglGetDisplay.argtypes = ctypes.c_void_p, [ctypes.c_void_p]
      e.eglInitialize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)]
      e.eglBindAPI.argtypes = [ctypes.c_uint]
      e.eglChooseConfig.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_void_p), ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
      e.eglCreateContext.restype, e.eglCreateContext.argtypes = ctypes.c_void_p, [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]
      e.eglMakeCurrent.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
      e.eglQueryString.restype, e.eglQueryString.argtypes = ctypes.c_char_p, [ctypes.c_void_p, ctypes.c_int]
      e.eglGetError.restype = ctypes.c_int

      self.dpy = None
      for get_dpy in (lambda: e.eglGetPlatformDisplay(EGL_PLATFORM_SURFACELESS_MESA, None, None), lambda: e.eglGetDisplay(EGL_DEFAULT_DISPLAY)):
        dpy = get_dpy()
        if dpy and e.eglInitialize(dpy, ctypes.byref(a:=ctypes.c_int()), ctypes.byref(b:=ctypes.c_int())):
          self.dpy, self.egl_major, self.egl_minor = dpy, a.value, b.value; break
      if self.dpy is None: raise RuntimeError(f"no EGL display (EGL error {hex(e.eglGetError())})")
      e.eglBindAPI(EGL_OPENGL_API)
      attrs = (ctypes.c_int * 7)(EGL_SURFACE_TYPE, EGL_PBUFFER_BIT, EGL_RENDERABLE_TYPE, EGL_OPENGL_BIT, EGL_NONE, 0, 0)
      self.cfg, n = ctypes.c_void_p(), ctypes.c_int()
      if not e.eglChooseConfig(self.dpy, attrs, ctypes.byref(self.cfg), 1, ctypes.byref(n)) or n.value == 0:
        raise RuntimeError("no EGL config for OpenGL")

      if forced == "compute": versions = [(4,6),(4,5),(4,4),(4,3)]
      elif forced == "image": versions = [(4,6),(4,5),(4,4),(4,3),(4,2)]
      elif forced == "texel": versions = [(4,6),(4,5),(4,4),(4,3),(4,2),(3,3)]
      elif forced == "float": versions = [(2,1)]
      else: versions = [(4,6),(4,5),(4,4),(4,3),(4,2),(3,3),(3,2),(3,1),(3,0),(2,1)]
      self.ctx = None
      for major, minor in versions:
        cattrs = [EGL_CONTEXT_MAJOR_VERSION, major, EGL_CONTEXT_MINOR_VERSION, minor]
        if (major, minor) >= (3, 2): cattrs += [EGL_CONTEXT_OPENGL_PROFILE_MASK, EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT]
        cattrs.append(EGL_NONE)
        if (ctx := e.eglCreateContext(self.dpy, self.cfg, None, (ctypes.c_int * len(cattrs))(*cattrs))):
          self.ctx, self.requested = ctx, (major, minor)
          if e.eglMakeCurrent(self.dpy, None, None, ctx): break
          self.ctx = None
      if self.ctx is None: raise RuntimeError(f"could not create an OpenGL context (EGL error {hex(e.eglGetError())})")
      self.proc = e.eglGetProcAddress

    self.lib = _load_lib("GL")
    def fn(name:str, restype, *argtypes):
      f = None
      if self.lib is not None:
        try: f = getattr(self.lib, name)
        except AttributeError: f = None
      if f is None:
        p = self.proc(name.encode())
        if not p:
          alts = {"glGenFramebuffers":"glGenFramebuffersEXT", "glDeleteFramebuffers":"glDeleteFramebuffersEXT",
                  "glBindFramebuffer":"glBindFramebufferEXT", "glFramebufferTexture2D":"glFramebufferTexture2DEXT",
                  "glCheckFramebufferStatus":"glCheckFramebufferStatusEXT"}
          if name in alts and (p := self.proc(alts[name].encode())): name = alts[name]
        if not p: raise RuntimeError(f"GL function {name} not found")
        return ctypes.CFUNCTYPE(restype, *argtypes)(p)
      f.restype, f.argtypes = restype, argtypes
      return f
    def optfn(name:str, restype, *argtypes):
      try: return fn(name, restype, *argtypes)
      except RuntimeError:
        def missing(*args): raise RuntimeError(f"GL function {name} is required by this tier but unavailable in this context")
        return missing
    def opt_none(name:str, restype, *argtypes):
      try: return fn(name, restype, *argtypes)
      except RuntimeError: return None
    self.glGetString = fn("glGetString", ctypes.c_char_p, ctypes.c_uint)
    self.glGetIntegerv = fn("glGetIntegerv", None, ctypes.c_uint, ctypes.POINTER(ctypes.c_int))
    self.glGetIntegeri_v = optfn("glGetIntegeri_v", None, ctypes.c_uint, ctypes.c_uint, ctypes.POINTER(ctypes.c_int))
    self.glGetError = fn("glGetError", ctypes.c_uint)
    self.glCreateShader = fn("glCreateShader", ctypes.c_uint, ctypes.c_uint)
    self.glShaderSource = fn("glShaderSource", None, ctypes.c_uint, ctypes.c_size_t, ctypes.POINTER(ctypes.c_char_p), ctypes.c_void_p)
    self.glCompileShader = fn("glCompileShader", None, ctypes.c_uint)
    self.glGetShaderiv = fn("glGetShaderiv", None, ctypes.c_uint, ctypes.c_uint, ctypes.POINTER(ctypes.c_int))
    self.glGetShaderInfoLog = fn("glGetShaderInfoLog", None, ctypes.c_uint, ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.c_char_p)
    self.glDeleteShader = fn("glDeleteShader", None, ctypes.c_uint)
    self.glCreateProgram = fn("glCreateProgram", ctypes.c_uint)
    self.glAttachShader = fn("glAttachShader", None, ctypes.c_uint, ctypes.c_uint)
    self.glLinkProgram = fn("glLinkProgram", None, ctypes.c_uint)
    self.glGetProgramiv = fn("glGetProgramiv", None, ctypes.c_uint, ctypes.c_uint, ctypes.POINTER(ctypes.c_int))
    self.glGetProgramInfoLog = fn("glGetProgramInfoLog", None, ctypes.c_uint, ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.c_char_p)
    self.glUseProgram = fn("glUseProgram", None, ctypes.c_uint)
    self.glDeleteProgram = fn("glDeleteProgram", None, ctypes.c_uint)
    self.glGetUniformLocation = fn("glGetUniformLocation", ctypes.c_int, ctypes.c_uint, ctypes.c_char_p)
    self.glUniform1i = fn("glUniform1i", None, ctypes.c_int, ctypes.c_int)
    self.glUniform1ui = optfn("glUniform1ui", None, ctypes.c_int, ctypes.c_uint)
    self.glUniform1f = fn("glUniform1f", None, ctypes.c_int, ctypes.c_float)
    self.glUniform1d = optfn("glUniform1d", None, ctypes.c_int, ctypes.c_double)
    self.glUniform1i64ARB = opt_none("glUniform1i64ARB", None, ctypes.c_int, ctypes.c_int64)
    self.glUniform1ui64ARB = opt_none("glUniform1ui64ARB", None, ctypes.c_int, ctypes.c_uint64)
    self.glUniform3i = fn("glUniform3i", None, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int)
    self.glUniform3ui = optfn("glUniform3ui", None, ctypes.c_int, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint)
    self.glGenBuffers = fn("glGenBuffers", None, ctypes.c_int, ctypes.POINTER(ctypes.c_uint))
    self.glBindBuffer = fn("glBindBuffer", None, ctypes.c_uint, ctypes.c_uint)
    self.glBufferData = fn("glBufferData", None, ctypes.c_uint, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_uint)
    self.glBufferSubData = fn("glBufferSubData", None, ctypes.c_uint, ctypes.c_int, ctypes.c_size_t, ctypes.c_void_p)
    self.glGetBufferSubData = fn("glGetBufferSubData", None, ctypes.c_uint, ctypes.c_int, ctypes.c_size_t, ctypes.c_void_p)
    self.glDeleteBuffers = fn("glDeleteBuffers", None, ctypes.c_int, ctypes.POINTER(ctypes.c_uint))
    self.glBindBufferBase = fn("glBindBufferBase", None, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint)
    self.glGenTextures = fn("glGenTextures", None, ctypes.c_int, ctypes.POINTER(ctypes.c_uint))
    self.glBindTexture = fn("glBindTexture", None, ctypes.c_uint, ctypes.c_uint)
    self.glActiveTexture = fn("glActiveTexture", None, ctypes.c_uint)
    self.glTexParameteri = fn("glTexParameteri", None, ctypes.c_uint, ctypes.c_uint, ctypes.c_int)
    self.glTexImage2D = fn("glTexImage2D", None, ctypes.c_uint, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint, ctypes.c_uint, ctypes.c_void_p)
    self.glTexSubImage2D = fn("glTexSubImage2D", None, ctypes.c_uint, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint, ctypes.c_uint, ctypes.c_void_p)
    self.glGetTexImage = fn("glGetTexImage", None, ctypes.c_uint, ctypes.c_int, ctypes.c_uint, ctypes.c_uint, ctypes.c_void_p)
    self.glDeleteTextures = fn("glDeleteTextures", None, ctypes.c_int, ctypes.POINTER(ctypes.c_uint))
    self.glBindImageTexture = optfn("glBindImageTexture", None, ctypes.c_uint, ctypes.c_uint, ctypes.c_int, ctypes.c_ubyte, ctypes.c_int, ctypes.c_uint, ctypes.c_uint)
    self.glGenFramebuffers = fn("glGenFramebuffers", None, ctypes.c_int, ctypes.POINTER(ctypes.c_uint))
    self.glDeleteFramebuffers = fn("glDeleteFramebuffers", None, ctypes.c_int, ctypes.POINTER(ctypes.c_uint))
    self.glBindFramebuffer = fn("glBindFramebuffer", None, ctypes.c_uint, ctypes.c_uint)
    self.glFramebufferTexture2D = fn("glFramebufferTexture2D", None, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.c_int)
    self.glCheckFramebufferStatus = fn("glCheckFramebufferStatus", ctypes.c_uint, ctypes.c_uint)
    self.glDrawBuffers = fn("glDrawBuffers", None, ctypes.c_int, ctypes.POINTER(ctypes.c_uint))
    self.glViewport = fn("glViewport", None, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int)
    self.glDrawArrays = fn("glDrawArrays", None, ctypes.c_uint, ctypes.c_int, ctypes.c_int)
    self.glBegin = opt_none("glBegin", None, ctypes.c_uint); self.glEnd = opt_none("glEnd", None)
    self.glVertex2f = opt_none("glVertex2f", None, ctypes.c_float, ctypes.c_float)
    self.glDispatchCompute = optfn("glDispatchCompute", None, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint)
    self.glMemoryBarrier = opt_none("glMemoryBarrier", None, ctypes.c_uint)
    self.glFinish = fn("glFinish", None)
    self.glDisable = fn("glDisable", None, ctypes.c_uint)
    self.glEnable = fn("glEnable", None, ctypes.c_uint)
    self.glPixelStorei = fn("glPixelStorei", None, ctypes.c_uint, ctypes.c_int)

    self.make_current()
    self.version = self._version()
    self.renderer_name = self.glGetString(GL_RENDERER).decode()
    self.exts = self._exts()
    self.is_compute = self.version >= (4, 3) and "GL_ARB_compute_shader" in self.exts and "GL_ARB_shader_storage_buffer_object" in self.exts
    self.has_images = self.version >= (4, 2) or "GL_ARB_shader_image_load_store" in self.exts
    self.has_int64 = "GL_ARB_gpu_shader_int64" in self.exts
    self.has_fp64 = self.version >= (4, 0) or "GL_ARB_gpu_shader_fp64" in self.exts
    self.has_float21 = self.version >= (3, 0) or ("GL_ARB_texture_float" in self.exts and
      ("GL_EXT_framebuffer_object" in self.exts or "GL_ARB_framebuffer_object" in self.exts) and
      ("GL_ARB_color_buffer_float" in self.exts or "GL_EXT_color_buffer_float" in self.exts))
    self.max_texture_size = self._int(GL_MAX_TEXTURE_SIZE)
    self.tex_width = min(self.tex_width, self.max_texture_size)
    self.max_image_units = self._int(GL_MAX_IMAGE_UNITS)
    self.max_wg = [self._inti(GL_MAX_COMPUTE_WORK_GROUP_SIZE, i) for i in range(3)] if self.is_compute else [1,1,1]
    self.max_wg_count = [self._inti(GL_MAX_COMPUTE_WORK_GROUP_COUNT, i) for i in range(3)] if self.is_compute else [0x8FFFFFFF]*3
    self.max_smem = self._int(GL_MAX_COMPUTE_SHARED_MEMORY_SIZE) if self.is_compute else 0
    self.tier = self._pick_tier(forced)
    self.vao = None
    if self.version >= (3, 0):
      self.glGenVertexArrays = fn("glGenVertexArrays", None, ctypes.c_int, ctypes.POINTER(ctypes.c_uint))
      self.glBindVertexArray = fn("glBindVertexArray", None, ctypes.c_uint)
      self.vao = ctypes.c_uint(); self.glGenVertexArrays(1, ctypes.byref(self.vao)); self.glBindVertexArray(self.vao.value)
    for cap in (GL_DEPTH_TEST, GL_BLEND, GL_CULL_FACE): self.glDisable(cap)
    self.glPixelStorei(GL_UNPACK_ALIGNMENT, 4); self.glPixelStorei(GL_PACK_ALIGNMENT, 4)
    self.fbo = ctypes.c_uint(); self.glGenFramebuffers(1, ctypes.byref(self.fbo))
    if self.tier == "image":
      self.fbo_tex = ctypes.c_uint(); self.glBindFramebuffer(GL_FRAMEBUFFER, self.fbo.value)
      self.glGenTextures(1, ctypes.byref(self.fbo_tex)); self.glBindTexture(GL_TEXTURE_2D, self.fbo_tex.value)
      self.glTexImage2D(GL_TEXTURE_2D, 0, GL_R8, 1024, 1024, 0, GL_RED, GL_UNSIGNED_BYTE, None)
      self.glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, self.fbo_tex.value, 0)
      if self.glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE: raise RuntimeError("GL image framebuffer incomplete")
      self.glBindFramebuffer(GL_FRAMEBUFFER, 0)

  def _pick_tier(self, forced:str) -> str:
    if forced in ("compute","image","texel","float"):
      if forced == "compute" and not self.is_compute: raise RuntimeError(f"GL_TIER=compute but {self.version} has no compute shaders")
      if forced == "image" and not self.has_images: raise RuntimeError(f"GL_TIER=image but {self.version} has no image load/store")
      if forced == "texel" and self.version < (3, 3): raise RuntimeError(f"GL_TIER=texel needs GL 3.3, got {self.version}")
      if forced == "float" and (self.version < (2, 1) or not self.has_float21):
        raise RuntimeError(f"GL_TIER=float needs GL 2.1 with float textures, FBO and color_buffer_float, got {self.version}")
      return forced
    if forced == "fragment": return "image" if self.has_images else "texel" if self.version >= (3,3) else "float"
    if self.is_compute: return "compute"
    if self.has_images: return "image"
    if self.version >= (3, 3): return "texel"
    if not self.has_float21: raise RuntimeError(f"GL {self.version} has no usable fallback tier (needs texelFetch at 3.3 or float FBO at 2.1)")
    return "float"

  def make_current(self):
    if self.current_tid != threading.get_ident():
      if self.egl_lib is None:
        self.glfw.glfwMakeContextCurrent(self.window)
      elif not self.egl_lib.eglMakeCurrent(self.dpy, None, None, self.ctx):
        raise RuntimeError(f"eglMakeCurrent failed (EGL error {hex(self.egl_lib.eglGetError())})")
      self.current_tid = threading.get_ident()

  def _version(self) -> tuple[int, int]:
    major, minor = ctypes.c_int(), ctypes.c_int()
    self.glGetIntegerv(GL_MAJOR_VERSION, ctypes.byref(major)); self.glGetIntegerv(GL_MINOR_VERSION, ctypes.byref(minor))
    self.glGetError()
    if major.value: return major.value, minor.value
    txt = self.glGetString(GL_VERSION).decode().split()[0]
    return tuple(int(x) for x in txt.split(".")[:2])

  def _exts(self) -> set[str]:
    if self.version >= (3, 0):
      self.glGetStringi = ctypes.CFUNCTYPE(ctypes.c_char_p, ctypes.c_uint, ctypes.c_uint)(self.proc(b"glGetStringi"))
      n = ctypes.c_int(); self.glGetIntegerv(GL_NUM_EXTENSIONS, ctypes.byref(n))
      return {self.glGetStringi(GL_EXTENSIONS, i).decode() for i in range(n.value)}
    return set(self.glGetString(GL_EXTENSIONS).decode().split())

  def barrier(self):
    if getattr(self, "glMemoryBarrier", None) is not None: self.glMemoryBarrier(GL_ALL_BARRIER_BITS)
    else: self.glFinish()

  def _int(self, name:int) -> int:
    v = ctypes.c_int(); self.glGetIntegerv(name, ctypes.byref(v)); return v.value
  def _inti(self, name:int, i:int) -> int:
    v = ctypes.c_int(); self.glGetIntegeri_v(name, i, ctypes.byref(v)); return v.value

  def arch(self) -> str:
    if self.tier == "compute":
      feats = ["compute"] + (["i64"] if self.has_int64 else []) + (["f64"] if self.has_fp64 else [])
      return f"gl,{self.version[0]}.{self.version[1]},{','.join(feats)},wg={'x'.join(map(str, self.max_wg))},smem={self.max_smem},gcount={'x'.join(map(str, self.max_wg_count))}"
    if self.tier == "image":
      feats = ["image"] + (["i64"] if self.has_int64 else []) + (["f64"] if self.has_fp64 else [])
      return f"gl,{self.version[0]}.{self.version[1]},{','.join(feats)},wg=1x1x1,smem=0,texmax={self.max_texture_size},imgs={self.max_image_units},tw={self.tex_width}"
    token = "texel" if self.tier == "texel" else "float21"
    return f"gl,{self.version[0]}.{self.version[1]},{token},wg=1x1x1,smem=0,texmax={self.max_texture_size},tw={self.tex_width}"

_CTX: GLContext|None = None
def gl_context() -> GLContext:
  global _CTX
  if _CTX is None: _CTX = GLContext()
  return _CTX

@dataclass(frozen=True)
class GLBuffer:
  kind:str
  id:int
  offset:int
  size:int
  width:int=0
  height:int=0
  fbo:int=0

def check_gl(ctx:GLContext):
  if (err:=ctx.glGetError()): raise RuntimeError(f"GL Error {hex(err)}")

class GLAllocator(Allocator['GLDevice']):
  lru = False
  def _alloc(self, size:int, options:BufferSpec) -> BufferStorage:
    ctx, dev, size = self.dev.ctx, self.dev, max(size, 1)
    if dev.tier == "compute":
      b = ctypes.c_uint(); ctx.glGenBuffers(1, ctypes.byref(b)); ctx.glBindBuffer(GL_SHADER_STORAGE_BUFFER, b.value)
      # narrow dtypes use 32-bit atomic read-modify-write; the backing SSBO must contain the whole word
      alloc_size = (size + 3) // 4 * 4
      ctx.glBufferData(GL_SHADER_STORAGE_BUFFER, alloc_size, None, GL_DYNAMIC_DRAW)
      check_gl(ctx); return BufferStorage(GLBuffer("ssbo", b.value, 0, alloc_size))
    t = ctypes.c_uint(); ctx.glGenTextures(1, ctypes.byref(t)); ctx.glBindTexture(GL_TEXTURE_2D, t.value)
    if dev.tier == "float":
      n, width = (size + 3) // 4, ctx.tex_width
      height = (n + width - 1) // width
      if height > ctx.max_texture_size: raise MemoryError(f"buffer of {size} bytes needs a {width}x{height} GL image")
      ctx.glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA32F_ARB, width, height, 0, GL_RGBA, GL_FLOAT, None)
      ctx.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST); ctx.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST)
      fbo = self._make_fbo(t.value); check_gl(ctx)
      return BufferStorage(GLBuffer("tex", t.value, 0, size, width, height, fbo))
    words = (size + 3) // 4
    width = ctx.tex_width if dev.tier == "texel" else min(ctx.max_texture_size, max(1, words))
    height = (words + width - 1) // width
    if height > ctx.max_texture_size: raise MemoryError(f"buffer of {size} bytes needs a {width}x{height} GL image")
    ctx.glTexImage2D(GL_TEXTURE_2D, 0, GL_R32UI, width, height, 0, GL_RED_INTEGER, GL_UNSIGNED_INT, None)
    ctx.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST); ctx.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST)
    fbo = self._make_fbo(t.value); check_gl(ctx)
    return BufferStorage(GLBuffer("tex", t.value, 0, size, width, height, fbo))

  def _make_fbo(self, tex:int) -> int:
    ctx = self.dev.ctx; fbo = ctypes.c_uint()
    ctx.glGenFramebuffers(1, ctypes.byref(fbo)); ctx.glBindFramebuffer(GL_FRAMEBUFFER, fbo.value)
    ctx.glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex, 0)
    ctx.glDrawBuffers(1, (ctypes.c_uint * 1)(GL_COLOR_ATTACHMENT0))
    if ctx.glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE:
      raise RuntimeError("GL texture framebuffer incomplete")
    ctx.glBindFramebuffer(GL_FRAMEBUFFER, 0)
    return fbo.value

  def _free(self, storage:BufferStorage, options:BufferSpec):
    self.dev.synchronize(); b, ctx = storage.buf, self.dev.ctx
    arr = (ctypes.c_uint * 1)(b.id)
    if b.kind == "ssbo": ctx.glDeleteBuffers(1, arr)
    else:
      if b.fbo: ctx.glDeleteFramebuffers(1, (ctypes.c_uint * 1)(b.fbo))
      ctx.glDeleteTextures(1, arr)

  def _copyin(self, dest:GLBuffer, src:memoryview):
    self.dev.synchronize(); ctx = self.dev.ctx; data = bytes(src.cast('B'))
    if dest.kind == "ssbo":
      ctx.glBindBuffer(GL_SHADER_STORAGE_BUFFER, dest.id); ctx.glBufferSubData(GL_SHADER_STORAGE_BUFFER, dest.offset, len(data), data)
    elif self.dev.tier == "float":
      assert dest.offset % 4 == 0, "GL 2.1 tier needs 4-byte aligned copies"
      assert len(data) % 4 == 0, "GL 2.1 tier needs whole floats"
      arr = self._read_rgba(dest)
      start = dest.offset // 4
      for i in range(len(data) // 4): arr[(start + i) * 4] = struct.unpack_from('<f', data, i * 4)[0]
      self._write_rgba(dest, arr)
    else: self._tex_write(dest, data)
    check_gl(ctx)

  def _copyout(self, dest:memoryview, src:GLBuffer):
    self.dev.synchronize(); ctx = self.dev.ctx
    if src.kind == "ssbo":
      buf = (ctypes.c_ubyte * dest.nbytes)(); ctx.glBindBuffer(GL_SHADER_STORAGE_BUFFER, src.id)
      ctx.glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, src.offset, dest.nbytes, buf); dest.cast('B')[:] = bytes(buf)
    elif self.dev.tier == "float":
      assert src.offset % 4 == 0 and dest.nbytes % 4 == 0, "GL 2.1 tier needs 4-byte aligned copies"
      arr = self._read_rgba(src); start = src.offset // 4
      dest.cast('B')[:] = b"".join(struct.pack('<f', arr[(start + i) * 4]) for i in range(dest.nbytes // 4))
    else:
      ctx.glBindTexture(GL_TEXTURE_2D, src.id); words = (ctypes.c_uint * (src.width * src.height))()
      ctx.glGetTexImage(GL_TEXTURE_2D, 0, GL_RED_INTEGER, GL_UNSIGNED_INT, words)
      dest.cast('B')[:] = bytes(words)[src.offset:src.offset + dest.nbytes]
    check_gl(ctx)

  def _read_rgba(self, b:GLBuffer):
    arr = (ctypes.c_float * (b.width * b.height * 4))(); self.dev.ctx.glBindTexture(GL_TEXTURE_2D, b.id)
    self.dev.ctx.glGetTexImage(GL_TEXTURE_2D, 0, GL_RGBA, GL_FLOAT, arr); return arr
  def _write_rgba(self, b:GLBuffer, arr):
    self.dev.ctx.glBindTexture(GL_TEXTURE_2D, b.id)
    self.dev.ctx.glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, b.width, b.height, GL_RGBA, GL_FLOAT, arr)

  def _tex_write(self, dest:GLBuffer, data:bytes):
    ctx = self.dev.ctx; ctx.glBindTexture(GL_TEXTURE_2D, dest.id)
    n, full = len(data), dest.width * dest.height * 4
    if dest.offset == 0 and n == dest.size:
      padded = data + b"\0" * (full - n)
      ctx.glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, dest.width, dest.height, GL_RED_INTEGER, GL_UNSIGNED_INT, (ctypes.c_ubyte * full).from_buffer_copy(padded)); return
    words = (ctypes.c_uint * (dest.width * dest.height))(); ctx.glGetTexImage(GL_TEXTURE_2D, 0, GL_RED_INTEGER, GL_UNSIGNED_INT, words)
    raw = bytearray(bytes(words)); raw[dest.offset:dest.offset + n] = data
    ctx.glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, dest.width, dest.height, GL_RED_INTEGER, GL_UNSIGNED_INT, (ctypes.c_ubyte * full).from_buffer_copy(raw))

  def _offset(self, buf:GLBuffer, size:int, offset:int) -> GLBuffer:
    return GLBuffer(buf.kind, buf.id, buf.offset + offset, buf.size, buf.width, buf.height, buf.fbo)

class GLProgram(Program['GLDevice']):
  def __init__(self, dev:'GLDevice', obj:TinyELF, links=None):
    self.dev, self.name, self.signature, self.src = dev, obj.name, obj.signature, obj.lib.decode()
    ctx = dev.ctx; self.tier = dev.tier
    self.slots = getattr(obj, "slots", ()) or tuple(range(len(self.signature)))
    self.out_slot = int(next((line.split(":")[1] for line in self.src.splitlines() if line.startswith("//TG_OUT:")), -1))
    self.out_idx = self.slots.index(self.out_slot) if self.out_slot in self.slots else -1
    self.globals = [slot for slot, (_, a, _, _) in zip(self.slots, self.signature) if a is not AddrSpace.ALU]
    self.bind = {slot: i for i, slot in enumerate(self.globals)}
    stages = [(GL_COMPUTE_SHADER, self.src)] if self.tier == "compute" else [(GL_VERTEX_SHADER, VERT[self.tier]), (GL_FRAGMENT_SHADER, self.src)]
    self.prog = self._compile(stages)
    self.loc = {}
    for i, (name, a, dt, shape) in enumerate(self.signature):
      slot = self.slots[i]
      if a is AddrSpace.ALU:
        vname = (name.replace(":", "_") if name is not None else f"data{slot}") + "_" + "_".join(map(str, shape))
        self.loc[("alu", i)] = ctx.glGetUniformLocation(self.prog, (vname + ("_u" if dt == dtypes.bool else "")).encode())
      else:
        self.loc[("off", i)] = ctx.glGetUniformLocation(self.prog, f"b{slot}_off".encode())
        if self.tier in ("texel", "float") and slot != self.out_slot:
          self.loc[("img", i)] = ctx.glGetUniformLocation(self.prog, f"img{slot}".encode())
          if self.tier == "float": self.loc[("th", i)] = ctx.glGetUniformLocation(self.prog, f"th{slot}".encode())
        if self.tier == "image": self.loc[("tw", i)] = ctx.glGetUniformLocation(self.prog, f"tw{slot}".encode())
    if self.tier in ("texel", "float"):
      self.loc["grid"] = ctx.glGetUniformLocation(self.prog, b"tg_grid"); self.loc["n"] = ctx.glGetUniformLocation(self.prog, b"tg_n")
    if self.tier == "image":
      self.loc["grid"] = ctx.glGetUniformLocation(self.prog, b"tg_grid"); self.loc["n"] = ctx.glGetUniformLocation(self.prog, b"tg_n")
      self.loc["base"] = ctx.glGetUniformLocation(self.prog, b"tg_base"); self.loc["tile"] = ctx.glGetUniformLocation(self.prog, b"tg_tile_w")

  def _compile(self, stages:list[tuple[int, str]]) -> int:
    ctx = self.dev.ctx; shaders = []
    for kind, src in stages:
      sh = ctx.glCreateShader(kind); sp = ctypes.c_char_p(src.encode())
      ctx.glShaderSource(sh, 1, ctypes.byref(sp), None); ctx.glCompileShader(sh)
      ok = ctypes.c_int(); ctx.glGetShaderiv(sh, GL_COMPILE_STATUS, ctypes.byref(ok))
      if not ok.value:
        log = (ctypes.c_char * 8192)(); ln = ctypes.c_int(); ctx.glGetShaderInfoLog(sh, 8192, ctypes.byref(ln), log)
        raise RuntimeError(f"GL shader compile failed:\n{log.value.decode()}\n{src}")
      shaders.append(sh)
    prog = ctx.glCreateProgram()
    for sh in shaders: ctx.glAttachShader(prog, sh)
    ctx.glLinkProgram(prog); ok = ctypes.c_int(); ctx.glGetProgramiv(prog, GL_LINK_STATUS, ctypes.byref(ok))
    log = (ctypes.c_char * 8192)(); ln = ctypes.c_int(); ctx.glGetProgramInfoLog(prog, 8192, ctypes.byref(ln), log)
    for sh in shaders: ctx.glDeleteShader(sh)
    if not ok.value: raise RuntimeError(f"GL program link failed:\n{log.value.decode()}\n{self.src}")
    return prog

  def __del__(self):
    try:
      if hasattr(self, 'dev') and hasattr(self, 'prog'): self.dev.ctx.glDeleteProgram(self.prog)
    except Exception: pass

  def __call__(self, *args, global_size:tuple[int,int,int]=(1,1,1), local_size:tuple[int,int,int]=(1,1,1),
               wait:bool=False, timeout:int|None=None, **kwargs) -> float|None:
    ctx = self.dev.ctx; ctx.make_current(); ctx.glUseProgram(self.prog)
    for i, (_, a, dt, _) in enumerate(self.signature):
      if a is AddrSpace.ALU:
        loc = self.loc[("alu", i)]
        if dt == dtypes.bool: ctx.glUniform1i(loc, int(bool(args[i])))
        elif dt in (dtypes.int8, dtypes.int16, dtypes.int32):
          if os.environ.get("GL_UNIFORM_DEBUG"): print("uniform", dt, loc, args[i])
          ctx.glUniform1i(loc, int(args[i]))
        elif dt in (dtypes.uint8, dtypes.uint16, dtypes.uint32): ctx.glUniform1ui(loc, int(args[i]))
        elif dt == dtypes.float: ctx.glUniform1f(loc, float(args[i]))
        elif dt == dtypes.float64: ctx.glUniform1d(loc, float(args[i]))
        elif dt == dtypes.int64:
          if ctx.glUniform1i64ARB is None: raise RuntimeError("int64 uniforms need GL_ARB_gpu_shader_int64")
          ctx.glUniform1i64ARB(loc, int(args[i]))
        elif dt == dtypes.uint64:
          if ctx.glUniform1ui64ARB is None: raise RuntimeError("uint64 uniforms need GL_ARB_gpu_shader_int64")
          ctx.glUniform1ui64ARB(loc, int(args[i]))
        else: raise RuntimeError(f"can't pass {dt} as a GL uniform")
      else:
        b:GLBuffer = args[i]
        if self.tier == "float":
          assert b.offset % 4 == 0, "GL 2.1 tier needs 4-byte aligned buffer views"
          ctx.glUniform1i(self.loc[("off", i)], b.offset // 4)
        else: ctx.glUniform1ui(self.loc[("off", i)], b.offset)
        if self.tier == "compute": ctx.glBindBufferBase(GL_SHADER_STORAGE_BUFFER, self.bind[self.slots[i]], b.id)
        elif self.tier == "image":
          ctx.glUniform1ui(self.loc[("tw", i)], b.width)
          ctx.glBindImageTexture(self.slots[i], b.id, 0, GL_FALSE, 0, GL_READ_WRITE, GL_R32UI)
        elif self.slots[i] != self.out_slot:
          ctx.glActiveTexture(GL_TEXTURE0 + self.slots[i]); ctx.glBindTexture(GL_TEXTURE_2D, b.id)
          ctx.glUniform1i(self.loc[("img", i)], self.slots[i])
          if self.tier == "float": ctx.glUniform1i(self.loc[("th", i)], b.height)

    if self.tier == "compute":
      ctx.barrier()
      if all(global_size): ctx.glDispatchCompute(*global_size)
      ctx.barrier()
    elif self.tier == "image":
      total = global_size[0] * global_size[1] * global_size[2]
      if total:
        ctx.glUniform3ui(self.loc["grid"], *global_size); ctx.glUniform1ui(self.loc["n"], total)
        ctx.glBindFramebuffer(GL_FRAMEBUFFER, ctx.fbo.value); ctx.glBindVertexArray(ctx.vao.value)
        TILE, base = 1024, 0
        while base < total:
          w = min(TILE, total - base); h = min(TILE, (total - base + w - 1) // w)
          ctx.glUniform1ui(self.loc["base"], base); ctx.glUniform1ui(self.loc["tile"], w)
          ctx.glViewport(0, 0, w, h); ctx.glDrawArrays(GL_TRIANGLES, 0, 3)
          base += w * h
        ctx.barrier()
      ctx.glBindFramebuffer(GL_FRAMEBUFFER, 0)
    elif self.tier in ("texel", "float"):
      total = global_size[0] * global_size[1] * global_size[2]
      if total and self.out_slot >= 0:
        out = args[self.out_idx]
        ctx.glUniform3i(self.loc["grid"], *global_size); ctx.glUniform1i(self.loc["n"], total)
        ctx.glBindFramebuffer(GL_FRAMEBUFFER, out.fbo or ctx.fbo.value)
        W, H = out.width, out.height
        if self.tier == "texel": ctx.glBindVertexArray(ctx.vao.value)
        y0 = 0
        while y0 < H:
          h = min(16384, H - y0); ctx.glViewport(0, y0, W, h)
          if self.tier == "texel":
            ctx.glDrawArrays(GL_TRIANGLES, 0, 3)
          else:
            if ctx.glBegin is None: raise RuntimeError("fixed-function GL is unavailable in this context")
            ctx.glBegin(GL_QUADS); ctx.glVertex2f(-1,-1); ctx.glVertex2f(1,-1); ctx.glVertex2f(1,1); ctx.glVertex2f(-1,1); ctx.glEnd()
          y0 += h
        ctx.barrier()
        ctx.glBindFramebuffer(GL_FRAMEBUFFER, 0)

    if DEBUG >= 1: check_gl(ctx)
    if wait:
      st = time.perf_counter(); ctx.glFinish(); return time.perf_counter() - st
    return None

VERT = {
  "texel": """#version 330 core
void main(){ vec2 p[3] = vec2[3](vec2(-1.0,-1.0), vec2(3.0,-1.0), vec2(-1.0,3.0)); gl_Position = vec4(p[gl_VertexID], 0.0, 1.0); }
""",
  "float": """#version 120
void main(){ gl_Position = gl_Vertex; }
""",
  "image": """#version 420
void main(){ vec2 p[3] = vec2[3](vec2(-1.0,-1.0), vec2(3.0,-1.0), vec2(-1.0,3.0)); gl_Position = vec4(p[gl_VertexID], 0.0, 1.0); }
""",
}

class GLDevice(Compiled):
  renderers = [GLComputeRenderer, GLImageRenderer, GLTexelRenderer, GLFloatRenderer]
  def __init__(self, device:str=""):
    ctx = gl_context(); self.ctx, self.tier = ctx, ctx.tier
    super().__init__(device, GLAllocator(self), GLProgram, arch=ctx.arch(), props={"device": ctx.renderer_name, "tier": ctx.tier})
    if DEBUG >= 1: print(f"GLDevice: {ctx.renderer_name} {ctx.version[0]}.{ctx.version[1]} tier={ctx.tier}")

  def count(self) -> int: return 1
  def synchronize(self, timeout:int|None=None):
    self.ctx.make_current(); self.ctx.glFinish()
