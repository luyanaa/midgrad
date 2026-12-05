from __future__ import annotations
import ctypes, struct, time
from dataclasses import dataclass
from tinygrad.device import Allocator, BufferStorage, BufferSpec, Compiled, MMIOInterface, Program
from tinygrad.dtype import AddrSpace, dtypes
from tinygrad.helpers import DEBUG, getenv
from tinygrad.renderer import TinyELF
from tinygrad.renderer.vulkan import VulkanRenderer, push_constant_layout
from tinygrad.runtime.autogen import vulkan as vk

VK_WHOLE_SIZE = 0xFFFFFFFFFFFFFFFF
VK_API_VERSION_1_0, VK_API_VERSION_1_1, VK_API_VERSION_1_2 = (1 << 22), (1 << 22) | (1 << 12), (1 << 22) | (2 << 12)

def check(res:int):
  if res != 0: raise RuntimeError(f"Vulkan Error {vk.enum_VkResult.get(res, res)}")

def hv(h) -> int: return ctypes.cast(h, ctypes.c_void_p).value
def handle(ty, v:int): return ctypes.cast(ctypes.c_void_p(v), ty)

@dataclass(frozen=True)
class VulkanBuffer:
  buf:int       # the VkBuffer handle as an int
  offset:int    # byte offset into the buffer
  ptr:int       # host mapped address of the buffer start
  size:int      # size of the underlying allocation

class VulkanAllocator(Allocator['VulkanDevice']):
  def _alloc(self, size:int, options:BufferSpec) -> BufferStorage:
    dev, size = self.dev, max(size, 1)
    buf = mem = None
    try:
      bci = vk.VkBufferCreateInfo(sType=vk.VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, size=size,
        usage=vk.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | vk.VK_BUFFER_USAGE_TRANSFER_SRC_BIT | vk.VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        sharingMode=vk.VK_SHARING_MODE_EXCLUSIVE)
      buf = vk.VkBuffer()
      check(vk.vkCreateBuffer(dev.device_res, ctypes.byref(bci), None, ctypes.byref(buf)))
      req = vk.VkMemoryRequirements()
      vk.vkGetBufferMemoryRequirements(dev.device_res, buf, ctypes.byref(req))
      mai = vk.VkMemoryAllocateInfo(sType=vk.VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, allocationSize=req.size,
                                    memoryTypeIndex=dev.find_memory_type(req.memoryTypeBits))
      mem = vk.VkDeviceMemory()
      check(vk.vkAllocateMemory(dev.device_res, ctypes.byref(mai), None, ctypes.byref(mem)))
      check(vk.vkBindBufferMemory(dev.device_res, buf, mem, 0))
      pp = ctypes.c_void_p()
      check(vk.vkMapMemory(dev.device_res, mem, 0, VK_WHOLE_SIZE, 0, ctypes.byref(pp)))
      return BufferStorage(VulkanBuffer(hv(buf), 0, pp.value, size), (mem, pp.value), MMIOInterface(pp.value, size, fmt='B'))
    except Exception:
      if mem is not None: vk.vkFreeMemory(dev.device_res, mem, None)
      if buf is not None: vk.vkDestroyBuffer(dev.device_res, buf, None)
      raise

  def _free(self, storage:BufferStorage, options:BufferSpec):
    self.dev.synchronize()
    mem, _ = storage.meta
    buf = handle(vk.VkBuffer, storage.buf.buf)
    vk.vkUnmapMemory(self.dev.device_res, mem)
    vk.vkDestroyBuffer(self.dev.device_res, buf, None)
    vk.vkFreeMemory(self.dev.device_res, mem, None)
    self.dev.reset_descriptors()

  def _copyin(self, dest:VulkanBuffer, src:memoryview):
    self.dev.synchronize()
    ctypes.memmove(dest.ptr, bytes(src.cast('B')), src.nbytes)

  def _copyout(self, dest:memoryview, src:VulkanBuffer):
    self.dev.synchronize()
    dest.cast('B')[:] = ctypes.string_at(src.ptr, dest.nbytes)

  def _offset(self, buf:VulkanBuffer, size:int, offset:int) -> VulkanBuffer:
    return VulkanBuffer(buf.buf, buf.offset + offset, buf.ptr + offset, buf.size)

class VulkanProgram(Program['VulkanDevice']):
  _uid = 0
  def __init__(self, dev:'VulkanDevice', obj:TinyELF, links=None):
    self.dev, self.name, self.signature = dev, obj.name, obj.signature
    VulkanProgram._uid += 1
    self.uid = VulkanProgram._uid

    # push constants hold the view offset of every buffer and the value of every scalar
    self.boffs, self.soffs, self.pc_size = push_constant_layout(tuple((i, a, dt) for i, (_, a, dt, _) in enumerate(self.signature)))
    if self.pc_size > dev.limits.maxPushConstantsSize:
      raise RuntimeError(f"kernel needs {self.pc_size} bytes of push constants, the device allows {dev.limits.maxPushConstantsSize}")

    code = (ctypes.c_uint32 * (len(obj.lib) // 4)).from_buffer_copy(obj.lib)
    smci = vk.VkShaderModuleCreateInfo(sType=vk.VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, codeSize=len(obj.lib), pCode=code)
    self.module = vk.VkShaderModule()
    check(vk.vkCreateShaderModule(dev.device_res, ctypes.byref(smci), None, ctypes.byref(self.module)))

    globals = [(i, a, dt) for i, (_, a, dt, _) in enumerate(self.signature) if a is not AddrSpace.ALU]
    bindings = (vk.VkDescriptorSetLayoutBinding * len(globals))(
      *(vk.VkDescriptorSetLayoutBinding(binding=i, descriptorType=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, descriptorCount=1,
                                        stageFlags=vk.VK_SHADER_STAGE_COMPUTE_BIT) for i, _, _ in globals))
    dslci = vk.VkDescriptorSetLayoutCreateInfo(sType=vk.VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                                               bindingCount=len(globals), pBindings=bindings)
    self.desc_layout = vk.VkDescriptorSetLayout()
    check(vk.vkCreateDescriptorSetLayout(dev.device_res, ctypes.byref(dslci), None, ctypes.byref(self.desc_layout)))

    pcr = vk.VkPushConstantRange(stageFlags=vk.VK_SHADER_STAGE_COMPUTE_BIT, offset=0, size=self.pc_size) if self.pc_size else None
    plci = vk.VkPipelineLayoutCreateInfo(sType=vk.VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, setLayoutCount=1,
                                         pSetLayouts=(vk.VkDescriptorSetLayout * 1)(self.desc_layout),
                                         pushConstantRangeCount=1 if pcr is not None else 0,
                                         pPushConstantRanges=ctypes.pointer(pcr) if pcr is not None else None)
    self.pipeline_layout = vk.VkPipelineLayout()
    check(vk.vkCreatePipelineLayout(dev.device_res, ctypes.byref(plci), None, ctypes.byref(self.pipeline_layout)))

    stage = vk.VkPipelineShaderStageCreateInfo(sType=vk.VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                                               stage=vk.VK_SHADER_STAGE_COMPUTE_BIT, module=self.module, pName=ctypes.cast(ctypes.c_char_p(b"main"), ctypes.POINTER(ctypes.c_char)))
    pci = vk.VkComputePipelineCreateInfo(sType=vk.VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, stage=stage, layout=self.pipeline_layout)
    self.pipeline = vk.VkPipeline()
    check(vk.vkCreateComputePipelines(dev.device_res, None, 1, ctypes.byref(pci), None, ctypes.byref(self.pipeline)))

  def __del__(self):
    if not hasattr(self, 'dev'): return
    try:
      dev = self.dev
      if hasattr(dev, 'device_res'):
        dev.synchronize()
        vk.vkDestroyPipeline(dev.device_res, self.pipeline, None)
        vk.vkDestroyPipelineLayout(dev.device_res, self.pipeline_layout, None)
        vk.vkDestroyDescriptorSetLayout(dev.device_res, self.desc_layout, None)
        vk.vkDestroyShaderModule(dev.device_res, self.module, None)
    except Exception: pass

  def __call__(self, *args, global_size:tuple[int,int,int]=(1,1,1), local_size:tuple[int,int,int]=(1,1,1),
               wait:bool=False, timeout:int|None=None, **kwargs) -> float|None:
    dev, pc = self.dev, bytearray(self.pc_size)
    handles:list[tuple[int, VulkanBuffer]] = []
    for i, (_, a, dt, _) in enumerate(self.signature):
      if a is AddrSpace.ALU:
        struct.pack_into({dtypes.float:'<f', dtypes.int32:'<i', dtypes.uint32:'<I', dtypes.bool:'<I', dtypes.int8:'<i', dtypes.uint8:'<I',
                          dtypes.int16:'<i', dtypes.uint16:'<I', dtypes.int64:'<q', dtypes.uint64:'<Q', dtypes.float64:'<d'}[dt], pc, self.soffs[i], args[i])
      else:
        b:VulkanBuffer = args[i]
        assert dt.itemsize < 4 or b.offset % dt.itemsize == 0, f"unaligned buffer view for {dt}: offset {b.offset}"
        struct.pack_into('<I', pc, self.boffs[i], b.offset)
        handles.append((i, b))

    dset = dev.get_descriptor_set(self, tuple((slot, b.buf) for slot, b in handles), handles)
    cmd, fence = dev.acquire_cmdbuf()
    bi = vk.VkCommandBufferBeginInfo(sType=vk.VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, flags=vk.VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT)
    check(vk.vkBeginCommandBuffer(cmd, ctypes.byref(bi)))
    vk.vkCmdBindPipeline(cmd, vk.VK_PIPELINE_BIND_POINT_COMPUTE, self.pipeline)
    vk.vkCmdBindDescriptorSets(cmd, vk.VK_PIPELINE_BIND_POINT_COMPUTE, self.pipeline_layout, 0, 1,
                               (vk.VkDescriptorSet * 1)(dset), 0, None)
    if self.pc_size:
      vk.vkCmdPushConstants(cmd, self.pipeline_layout, vk.VK_SHADER_STAGE_COMPUTE_BIT, 0, self.pc_size,
                            (ctypes.c_ubyte * self.pc_size).from_buffer_copy(pc))
    dev.cmd_memory_barrier(cmd, vk.VK_ACCESS_HOST_WRITE_BIT | vk.VK_ACCESS_SHADER_WRITE_BIT,
                           vk.VK_ACCESS_SHADER_READ_BIT | vk.VK_ACCESS_SHADER_WRITE_BIT)
    vk.vkCmdDispatch(cmd, *global_size)
    dev.cmd_memory_barrier(cmd, vk.VK_ACCESS_SHADER_WRITE_BIT, vk.VK_ACCESS_HOST_READ_BIT | vk.VK_ACCESS_SHADER_READ_BIT)
    check(vk.vkEndCommandBuffer(cmd))
    value = dev.submit(cmd, fence)
    if not wait: return None
    st = time.perf_counter()
    check(vk.vkWaitForFences(dev.device_res, 1, (vk.VkFence * 1)(fence), 1, int((timeout if timeout is not None else dev.wait_timeout_ms) * 1_000_000)))
    dev.reclaim()
    dev.timeline.host.view(fmt='Q')[0] = value
    return time.perf_counter() - st

class VulkanDevice(Compiled):
  renderers = [VulkanRenderer]
  def __init__(self, device:str=""):
    self.pending:list[tuple] = []
    self.free_cmdbufs:list[tuple] = []
    self.desc_cache:dict[tuple, tuple] = {}
    self.timeline_value = 0
    self.ready = False

    # instance and physical device
    app = vk.VkApplicationInfo(sType=vk.VK_STRUCTURE_TYPE_APPLICATION_INFO, apiVersion=VK_API_VERSION_1_0)
    ici = vk.VkInstanceCreateInfo(sType=vk.VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, pApplicationInfo=ctypes.pointer(app))
    self.instance = vk.VkInstance()
    check(vk.vkCreateInstance(ctypes.byref(ici), None, ctypes.byref(self.instance)))
    count = ctypes.c_uint32()
    check(vk.vkEnumeratePhysicalDevices(self.instance, ctypes.byref(count), None))
    if count.value == 0: raise RuntimeError("no Vulkan physical devices found")
    phys = (vk.VkPhysicalDevice * count.value)()
    check(vk.vkEnumeratePhysicalDevices(self.instance, ctypes.byref(count), phys))
    props = []
    for p in phys:
      pr = vk.VkPhysicalDeviceProperties()
      vk.vkGetPhysicalDeviceProperties(p, ctypes.byref(pr))
      props.append(pr)
    want = getenv("VULKAN_DEVICE", "")
    names = [bytes(pr.deviceName).split(b"\0")[0].decode() for pr in props]
    if want.isdigit(): idx = int(want)
    elif want: idx = next(i for i, n in enumerate(names) if want.lower() in n.lower())
    else: idx = int(device.split(":")[1]) if ":" in device and device.split(":")[1].isdigit() else 0
    if idx >= count.value: raise RuntimeError(f"Vulkan device {idx} not found, have {names}")
    self.phys, self.props_obj = phys[idx], props[idx]
    self.device_name, self.limits = names[idx], self.props_obj.limits

    feats = vk.VkPhysicalDeviceFeatures()
    vk.vkGetPhysicalDeviceFeatures(self.phys, ctypes.byref(feats))
    self.features = feats
    enabled = vk.VkPhysicalDeviceFeatures()
    for f in ("shaderInt64", "shaderFloat64"): setattr(enabled, f, 1 if getattr(feats, f) else 0)

    # a compute queue is all compute backends need
    qcnt = ctypes.c_uint32()
    vk.vkGetPhysicalDeviceQueueFamilyProperties(self.phys, ctypes.byref(qcnt), None)
    qfams = (vk.VkQueueFamilyProperties * qcnt.value)()
    vk.vkGetPhysicalDeviceQueueFamilyProperties(self.phys, ctypes.byref(qcnt), qfams)
    self.queue_family = next((i for i, q in enumerate(qfams) if q.queueFlags & vk.VK_QUEUE_COMPUTE_BIT), None)
    if self.queue_family is None: raise RuntimeError(f"{self.device_name} has no compute queue")

    prio = (ctypes.c_float * 1)(1.0)
    qci = vk.VkDeviceQueueCreateInfo(sType=vk.VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, queueFamilyIndex=self.queue_family,
                                     queueCount=1, pQueuePriorities=prio)
    dci = vk.VkDeviceCreateInfo(sType=vk.VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, queueCreateInfoCount=1,
                                pQueueCreateInfos=ctypes.pointer(qci), pEnabledFeatures=ctypes.pointer(enabled))
    self.device_res = vk.VkDevice()
    check(vk.vkCreateDevice(self.phys, ctypes.byref(dci), None, ctypes.byref(self.device_res)))
    self.queue = vk.VkQueue()
    vk.vkGetDeviceQueue(self.device_res, self.queue_family, 0, ctypes.byref(self.queue))

    self.mem_props = vk.VkPhysicalDeviceMemoryProperties()
    vk.vkGetPhysicalDeviceMemoryProperties(self.phys, ctypes.byref(self.mem_props))

    cpci = vk.VkCommandPoolCreateInfo(sType=vk.VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
                                      flags=vk.VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, queueFamilyIndex=self.queue_family)
    self.cmd_pool = vk.VkCommandPool()
    check(vk.vkCreateCommandPool(self.device_res, ctypes.byref(cpci), None, ctypes.byref(self.cmd_pool)))

    sizes = (vk.VkDescriptorPoolSize * 1)(vk.VkDescriptorPoolSize(type=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, descriptorCount=1024))
    dpci = vk.VkDescriptorPoolCreateInfo(sType=vk.VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, maxSets=1024, poolSizeCount=1, pPoolSizes=sizes)
    self.desc_pool = vk.VkDescriptorPool()
    check(vk.vkCreateDescriptorPool(self.device_res, ctypes.byref(dpci), None, ctypes.byref(self.desc_pool)))

    api = self.props_obj.apiVersion
    feats_str = (",i64" if feats.shaderInt64 else "") + (",f64" if feats.shaderFloat64 else "")
    arch = f"vulkan,{api >> 22}.{(api >> 12) & 0x3ff},wg={self.limits.maxComputeWorkGroupSize[0]}:{self.limits.maxComputeWorkGroupSize[1]}:{self.limits.maxComputeWorkGroupSize[2]}" \
           f",smem={self.limits.maxComputeSharedMemorySize},inv={self.limits.maxComputeWorkGroupInvocations}" + feats_str
    super().__init__(device, VulkanAllocator(self), VulkanProgram, arch=arch, props={"device": self.device_name})
    self.ready = True
    if DEBUG >= 1: print(f"VulkanDevice: {self.device_name} api {api >> 22}.{(api >> 12) & 0x3ff}, {len(names)} device(s), compute queue {self.queue_family}")

  def find_memory_type(self, bits:int) -> int:
    best = None
    for i in range(self.mem_props.memoryTypeCount):
      if not bits & (1 << i): continue
      flags = self.mem_props.memoryTypes[i].propertyFlags
      if flags & vk.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT and flags & vk.VK_MEMORY_PROPERTY_HOST_COHERENT_BIT:
        if flags & vk.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT: return i
        if best is None: best = i
    if best is None: raise MemoryError(f"{self.device_name} has no host visible coherent memory")
    return best

  def cmd_memory_barrier(self, cmd, src:int, dst:int):
    mb = vk.VkMemoryBarrier(sType=vk.VK_STRUCTURE_TYPE_MEMORY_BARRIER, srcAccessMask=src, dstAccessMask=dst)
    vk.vkCmdPipelineBarrier(cmd, vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                            1, ctypes.byref(mb), 0, None, 0, None)

  def acquire_cmdbuf(self):
    self.reclaim()
    if not self.free_cmdbufs:
      ai = vk.VkCommandBufferAllocateInfo(sType=vk.VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, commandPool=self.cmd_pool,
                                          level=vk.VK_COMMAND_BUFFER_LEVEL_PRIMARY, commandBufferCount=1)
      cmd = vk.VkCommandBuffer()
      check(vk.vkAllocateCommandBuffers(self.device_res, ctypes.byref(ai), ctypes.byref(cmd)))
      fi = vk.VkFenceCreateInfo(sType=vk.VK_STRUCTURE_TYPE_FENCE_CREATE_INFO)
      fence = vk.VkFence()
      check(vk.vkCreateFence(self.device_res, ctypes.byref(fi), None, ctypes.byref(fence)))
      self.free_cmdbufs.append((cmd, fence))
    cmd, fence = self.free_cmdbufs.pop()
    check(vk.vkResetFences(self.device_res, 1, (vk.VkFence * 1)(fence)))
    check(vk.vkResetCommandBuffer(cmd, 0))
    return cmd, fence

  def submit(self, cmd, fence) -> int:
    si = vk.VkSubmitInfo(sType=vk.VK_STRUCTURE_TYPE_SUBMIT_INFO, commandBufferCount=1, pCommandBuffers=(vk.VkCommandBuffer * 1)(cmd))
    check(vk.vkQueueSubmit(self.queue, 1, ctypes.byref(si), fence))
    self.timeline_value += 1
    self.timeline.host.view(fmt='Q')[1] = self.timeline_value
    self.pending.append((cmd, fence))
    return self.timeline_value

  def reclaim(self):
    keep = []
    for cmd, fence in self.pending:
      if vk.vkGetFenceStatus(self.device_res, fence) == vk.VK_SUCCESS: self.free_cmdbufs.append((cmd, fence))
      else: keep.append((cmd, fence))
    self.pending = keep

  def synchronize(self, timeout:int|None=None):
    if not self.ready: return
    self.reclaim()
    if self.pending:
      check(vk.vkQueueWaitIdle(self.queue))
      self.reclaim()
    self.timeline.host.view(fmt='Q')[0] = self.timeline_value

  def get_descriptor_set(self, prog:VulkanProgram, key:tuple, handles:list[tuple[int, VulkanBuffer]]):
    if (ds := self.desc_cache.get((prog.uid, key))) is not None: return ds
    for retry in (0, 1):
      ai = vk.VkDescriptorSetAllocateInfo(sType=vk.VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, descriptorPool=self.desc_pool,
                                          descriptorSetCount=1, pSetLayouts=(vk.VkDescriptorSetLayout * 1)(prog.desc_layout))
      ds = vk.VkDescriptorSet()
      try:
        check(vk.vkAllocateDescriptorSets(self.device_res, ctypes.byref(ai), ctypes.byref(ds)))
        break
      except RuntimeError:
        if retry: raise
        self.reset_descriptors()
    infos = (vk.VkDescriptorBufferInfo * len(handles))(
      *(vk.VkDescriptorBufferInfo(buffer=handle(vk.VkBuffer, b.buf), offset=0, range=VK_WHOLE_SIZE) for _, b in handles))
    writes = (vk.VkWriteDescriptorSet * len(handles))(
      *(vk.VkWriteDescriptorSet(sType=vk.VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, dstSet=ds, dstBinding=slot, descriptorCount=1,
                                descriptorType=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, pBufferInfo=ctypes.pointer(infos[j]))
        for j, (slot, _) in enumerate(handles)))
    if handles: vk.vkUpdateDescriptorSets(self.device_res, len(handles), writes, 0, None)
    self.desc_cache[(prog.uid, key)] = ds
    return ds

  def reset_descriptors(self):
    self.synchronize()
    check(vk.vkResetDescriptorPool(self.device_res, self.desc_pool, 0))
    self.desc_cache.clear()

  def finalize(self):
    try: self.synchronize()
    except Exception: pass
