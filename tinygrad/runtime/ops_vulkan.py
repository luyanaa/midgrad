from __future__ import annotations
import ctypes, hashlib, struct, time
from dataclasses import dataclass, field
from tinygrad.device import Allocator, BufferStorage, BufferSpec, Compiled, MMIOInterface, Program
from tinygrad.dtype import AddrSpace, dtypes
from tinygrad.helpers import DEBUG, getenv, diskcache_get, diskcache_put, is_image_shape
from tinygrad.renderer import TinyELF
from tinygrad.renderer.vulkan import VulkanRenderer, VulkanCoopMatRenderer, push_constant_layout
from tinygrad.runtime.autogen import vulkan as vk
from tinygrad.runtime.support.capabilities import detect_vulkan, VK_FEATURES

VK_WHOLE_SIZE = 0xFFFFFFFFFFFFFFFF
VK_API_VERSION_1_0 = (1 << 22)
VK_API_VERSION_1_1 = (1 << 22) | (1 << 12)
VK_API_VERSION_1_2 = (1 << 22) | (2 << 12)
VK_QUEUE_FAMILY_IGNORED = 0xFFFFFFFF
VK_MAX_TIMESTAMPS = 1024
VK_MAX_RECORDS = 64
VK_BLOCK_SIZE = 16 * 1024 * 1024
PIPELINE_CACHE_NAME = "vulkan_pipeline_cache"

def check(res:int):
  if res != 0: raise RuntimeError(f"Vulkan Error {vk.enum_VkResult.get(res, res)}")

def hv(h) -> int: return ctypes.cast(h, ctypes.c_void_p).value
def handle(ty, v:int): return ctypes.cast(ctypes.c_void_p(v), ty)
def cstr(b:bytes): return ctypes.cast(ctypes.c_char_p(b), ctypes.POINTER(ctypes.c_char))
def str_array(names:list[str]):
  return (ctypes.POINTER(ctypes.c_char) * len(names))(*[cstr(n.encode()) for n in names]) if names else None

@dataclass
class VulkanBufferState:
  access:int = 0
  stage:int = 0

@dataclass
class VulkanBuffer:
  buf:int
  offset:int
  ptr:int
  size:int
  state:VulkanBufferState
  image:int = 0
  view:int = 0
  width:int = 0
  height:int = 0
  layout:int = 0

@dataclass
class VulkanBlock:
  buf:int
  mem:object
  ptr:int
  size:int
  kind:str
  align:int = 16
  free:list[tuple[int, int]] = field(default_factory=list)

  def alloc(self, size:int, align:int) -> int:
    align = max(align, self.align)
    for i, (off, n) in enumerate(self.free):
      start = (off + align - 1) // align * align
      if start + size <= off + n:
        self.free[i] = (start + size, off + n - start - size)
        if self.free[i][1] == 0: self.free.pop(i)
        if start > off: self.free.append((off, start - off)); self.free.sort()
        return start
    raise MemoryError("block full")

  def release(self, off:int, size:int):
    self.free.append((off, size)); self.free.sort()
    merged = []
    for o, n in self.free:
      if merged and merged[-1][0] + merged[-1][1] == o: merged[-1] = (merged[-1][0], merged[-1][1] + n)
      else: merged.append((o, n))
    self.free = merged

  @property
  def used(self) -> int: return self.size - sum(n for _, n in self.free)

class VulkanAllocator(Allocator['VulkanDevice']):
  def _alloc(self, size:int, options:BufferSpec) -> BufferStorage:
    if options.image is not None: return self._alloc_image(options.image)
    dev, size = self.dev, max(size, 1)
    kind = "host" if (options.host or options.cpu_access) else "device"
    block, off = None, None
    for b in dev.blocks:
      if b.kind != kind: continue
      try: off = b.alloc(size, b.align); block = b; break
      except MemoryError: pass
    if block is None:
      try:
        block = self._new_block(kind, size); off = block.alloc(size, block.align)
      except (RuntimeError, MemoryError):
        if kind == "device":
          block = self._new_block("host", size); off = block.alloc(size, block.align)
        else: raise
    ptr = block.ptr + off if block.ptr else 0
    return BufferStorage(VulkanBuffer(block.buf, off, ptr, size, VulkanBufferState()), (block, off, size),
                         MMIOInterface(ptr, size, fmt='B') if ptr else None)

  def _new_block(self, kind:str, size:int) -> VulkanBlock:
    dev = self.dev
    block_size = max(VK_BLOCK_SIZE, size)
    block_size = (block_size + dev.buffer_alignment - 1) // dev.buffer_alignment * dev.buffer_alignment
    buf = vk.VkBuffer()
    bci = vk.VkBufferCreateInfo(sType=vk.VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, size=block_size,
      usage=vk.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | vk.VK_BUFFER_USAGE_TRANSFER_SRC_BIT | vk.VK_BUFFER_USAGE_TRANSFER_DST_BIT,
      sharingMode=vk.VK_SHARING_MODE_CONCURRENT if dev.transfer_family is not None and dev.transfer_family != dev.queue_family else vk.VK_SHARING_MODE_EXCLUSIVE,
      queueFamilyIndexCount=2 if dev.transfer_family is not None and dev.transfer_family != dev.queue_family else 0,
      pQueueFamilyIndices=(ctypes.c_uint32 * 2)(dev.queue_family, dev.transfer_family) if dev.transfer_family is not None and dev.transfer_family != dev.queue_family else None)
    check(vk.vkCreateBuffer(dev.device_res, ctypes.byref(bci), None, ctypes.byref(buf)))
    req = vk.VkMemoryRequirements(); vk.vkGetBufferMemoryRequirements(dev.device_res, buf, ctypes.byref(req))
    align = max(dev.buffer_alignment, req.alignment)
    mem_type = dev.find_memory_type(req.memoryTypeBits, kind)
    mai = vk.VkMemoryAllocateInfo(sType=vk.VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, allocationSize=req.size, memoryTypeIndex=mem_type)
    mem = vk.VkDeviceMemory(); check(vk.vkAllocateMemory(dev.device_res, ctypes.byref(mai), None, ctypes.byref(mem)))
    check(vk.vkBindBufferMemory(dev.device_res, buf, mem, 0))
    ptr = 0
    if dev.mem_props.memoryTypes[mem_type].propertyFlags & vk.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT:
      pp = ctypes.c_void_p(); check(vk.vkMapMemory(dev.device_res, mem, 0, VK_WHOLE_SIZE, 0, ctypes.byref(pp))); ptr = pp.value
    block = VulkanBlock(hv(buf), mem, ptr, block_size, kind, align, [(0, block_size)])
    dev.blocks.append(block); dev.stats["blocks"] += 1
    return block

  def _alloc_image(self, image:tuple[int, int]) -> BufferStorage:
    dev, (h, w) = self.dev, image
    ici = vk.VkImageCreateInfo(sType=vk.VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, imageType=vk.VK_IMAGE_TYPE_2D,
      format=vk.VK_FORMAT_R32_SFLOAT, extent=vk.VkExtent3D(width=w, height=h, depth=1), mipLevels=1, arrayLayers=1,
      samples=vk.VK_SAMPLE_COUNT_1_BIT, tiling=vk.VK_IMAGE_TILING_OPTIMAL,
      usage=vk.VK_IMAGE_USAGE_STORAGE_BIT | vk.VK_IMAGE_USAGE_TRANSFER_SRC_BIT | vk.VK_IMAGE_USAGE_TRANSFER_DST_BIT,
      sharingMode=vk.VK_SHARING_MODE_CONCURRENT if dev.transfer_family is not None and dev.transfer_family != dev.queue_family else vk.VK_SHARING_MODE_EXCLUSIVE,
      queueFamilyIndexCount=2 if dev.transfer_family is not None and dev.transfer_family != dev.queue_family else 0,
      pQueueFamilyIndices=(ctypes.c_uint32 * 2)(dev.queue_family, dev.transfer_family) if dev.transfer_family is not None and dev.transfer_family != dev.queue_family else None,
      initialLayout=vk.VK_IMAGE_LAYOUT_UNDEFINED)
    img = vk.VkImage(); check(vk.vkCreateImage(dev.device_res, ctypes.byref(ici), None, ctypes.byref(img)))
    req = vk.VkMemoryRequirements(); vk.vkGetImageMemoryRequirements(dev.device_res, img, ctypes.byref(req))
    mai = vk.VkMemoryAllocateInfo(sType=vk.VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, allocationSize=req.size,
                                  memoryTypeIndex=dev.find_memory_type(req.memoryTypeBits, "device"))
    mem = vk.VkDeviceMemory(); check(vk.vkAllocateMemory(dev.device_res, ctypes.byref(mai), None, ctypes.byref(mem)))
    check(vk.vkBindImageMemory(dev.device_res, img, mem, 0))
    ivci = vk.VkImageViewCreateInfo(sType=vk.VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, image=img, viewType=vk.VK_IMAGE_VIEW_TYPE_2D,
      format=vk.VK_FORMAT_R32_SFLOAT, subresourceRange=vk.VkImageSubresourceRange(aspectMask=vk.VK_IMAGE_ASPECT_COLOR_BIT,
      baseMipLevel=0, levelCount=1, baseArrayLayer=0, layerCount=1))
    view = vk.VkImageView(); check(vk.vkCreateImageView(dev.device_res, ctypes.byref(ivci), None, ctypes.byref(view)))
    buf = VulkanBuffer(0, 0, 0, w * h * 4, VulkanBufferState(), image=hv(img), view=hv(view), width=w, height=h,
                       layout=vk.VK_IMAGE_LAYOUT_UNDEFINED)
    dev.stats["blocks"] += 1; dev.stats["images"] += 1
    return BufferStorage(buf, (img, view, mem, h, w), None)

  def _free(self, storage:BufferStorage, options:BufferSpec):
    self.dev.synchronize()
    if storage.buf.image:
      img, view, mem, _, _ = storage.meta
      vk.vkDestroyImageView(self.dev.device_res, view, None)
      vk.vkDestroyImage(self.dev.device_res, handle(vk.VkImage, storage.buf.image), None)
      vk.vkFreeMemory(self.dev.device_res, mem, None)
      return
    block, off, size = storage.meta
    block.release(off, size)
    if block.used == 0 and block in self.dev.blocks:
      self.dev.blocks.remove(block)
      if block.ptr: vk.vkUnmapMemory(self.dev.device_res, block.mem)
      vk.vkDestroyBuffer(self.dev.device_res, handle(vk.VkBuffer, block.buf), None)
      vk.vkFreeMemory(self.dev.device_res, block.mem, None)

  def _copyin(self, dest:VulkanBuffer, src:memoryview):
    self.dev.synchronize(); data = bytes(src.cast('B'))
    if dest.image:
      staging = self._alloc(dest.size, BufferSpec(host=True))
      try:
        ctypes.memset(staging.buf.ptr, 0, dest.size)
        ctypes.memmove(staging.buf.ptr, data, min(len(data), dest.size))
        self.dev.image_transfer(staging.buf, dest, upload=True)
      finally: self._free(staging, BufferSpec(host=True))
      return
    if dest.ptr:
      ctypes.memmove(dest.ptr, data, len(data)); dest.state.access = vk.VK_ACCESS_HOST_WRITE_BIT; dest.state.stage = vk.VK_PIPELINE_STAGE_HOST_BIT
      return
    staging = self._alloc(len(data), BufferSpec(host=True))
    try:
      ctypes.memmove(staging.buf.ptr, data, len(data))
      self.dev.transfer_copy(staging.buf, dest)
      dest.state.access = vk.VK_ACCESS_TRANSFER_WRITE_BIT; dest.state.stage = vk.VK_PIPELINE_STAGE_TRANSFER_BIT
    finally:
      self._free(staging, BufferSpec(host=True))

  def _copyout(self, dest:memoryview, src:VulkanBuffer):
    if dest.nbytes == 0: return
    self.dev.synchronize()
    if src.image:
      staging = self._alloc(src.size, BufferSpec(host=True))
      try:
        self.dev.image_transfer(staging.buf, src, upload=False)
        dest.cast('B')[:] = ctypes.string_at(staging.buf.ptr, dest.nbytes)
      finally: self._free(staging, BufferSpec(host=True))
      return
    if src.ptr:
      dest.cast('B')[:] = ctypes.string_at(src.ptr, dest.nbytes); return
    staging = self._alloc(dest.nbytes, BufferSpec(host=True))
    try:
      self.dev.transfer_copy(src, staging.buf)
      dest.cast('B')[:] = ctypes.string_at(staging.buf.ptr, dest.nbytes)
    finally:
      self._free(staging, BufferSpec(host=True))

  def _offset(self, buf:VulkanBuffer, size:int, offset:int) -> VulkanBuffer:
    if buf.image:
      if offset != 0: raise RuntimeError("image buffers cannot be offset")
      return buf
    return VulkanBuffer(buf.buf, buf.offset + offset, buf.ptr + offset if buf.ptr else 0, size, buf.state)

@dataclass
class VulkanSlot:
  cmdbuf:object
  fence:object
  query_pool:object
  desc_pool:object
  desc_cache:dict = field(default_factory=dict)
  query_count:int = 0
  records:int = 0
  submission_id:int = 0

class VulkanQueue:
  def __init__(self, dev:'VulkanDevice'):
    self.dev, self.free, self.pending, self.open = dev, [], [], None
    self.submission_id = 0

  def _new_slot(self) -> VulkanSlot:
    dev = self.dev
    ai = vk.VkCommandBufferAllocateInfo(sType=vk.VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, commandPool=dev.cmd_pool,
                                        level=vk.VK_COMMAND_BUFFER_LEVEL_PRIMARY, commandBufferCount=1)
    cmd = vk.VkCommandBuffer(); check(vk.vkAllocateCommandBuffers(dev.device_res, ctypes.byref(ai), ctypes.byref(cmd)))
    fi = vk.VkFenceCreateInfo(sType=vk.VK_STRUCTURE_TYPE_FENCE_CREATE_INFO)
    fence = vk.VkFence(); check(vk.vkCreateFence(dev.device_res, ctypes.byref(fi), None, ctypes.byref(fence)))
    qpci = vk.VkQueryPoolCreateInfo(sType=vk.VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, queryType=vk.VK_QUERY_TYPE_TIMESTAMP, queryCount=VK_MAX_TIMESTAMPS)
    qp = vk.VkQueryPool(); check(vk.vkCreateQueryPool(dev.device_res, ctypes.byref(qpci), None, ctypes.byref(qp)))
    dp = None
    if not dev.push_descriptor:
      sizes = (vk.VkDescriptorPoolSize * 1)(vk.VkDescriptorPoolSize(type=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, descriptorCount=VK_MAX_RECORDS * 64))
      dpci = vk.VkDescriptorPoolCreateInfo(sType=vk.VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, maxSets=VK_MAX_RECORDS, poolSizeCount=1, pPoolSizes=sizes)
      dp = vk.VkDescriptorPool(); check(vk.vkCreateDescriptorPool(dev.device_res, ctypes.byref(dpci), None, ctypes.byref(dp)))
    return VulkanSlot(cmd, fence, qp, dp)

  def _acquire(self) -> VulkanSlot:
    self.reclaim()
    slot = self.free.pop() if self.free else self._new_slot()
    check(vk.vkResetFences(self.dev.device_res, 1, (vk.VkFence * 1)(slot.fence)))
    check(vk.vkResetCommandBuffer(slot.cmdbuf, 0))
    if slot.desc_pool is not None:
      check(vk.vkResetDescriptorPool(self.dev.device_res, slot.desc_pool, 0)); self.dev.stats["desc_pool_resets"] += 1
    slot.desc_cache.clear(); slot.query_count = 0; slot.records = 0
    bi = vk.VkCommandBufferBeginInfo(sType=vk.VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, flags=vk.VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT)
    check(vk.vkBeginCommandBuffer(slot.cmdbuf, ctypes.byref(bi)))
    vk.vkCmdResetQueryPool(slot.cmdbuf, slot.query_pool, 0, VK_MAX_TIMESTAMPS)
    self.open = slot
    return slot

  def _desc_set(self, slot:VulkanSlot, prog:'VulkanProgram', handles:list[tuple[int, VulkanBuffer]]):
    key = (prog.uid, tuple((b.buf, b.image, b.view) for _, b in handles))
    if (dset := slot.desc_cache.get(key)) is not None: return dset
    ai = vk.VkDescriptorSetAllocateInfo(sType=vk.VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, descriptorPool=slot.desc_pool,
                                        descriptorSetCount=1, pSetLayouts=(vk.VkDescriptorSetLayout * 1)(prog.desc_layout))
    dset = vk.VkDescriptorSet(); check(vk.vkAllocateDescriptorSets(self.dev.device_res, ctypes.byref(ai), ctypes.byref(dset)))
    if prog.update_template is not None:
      infos = (vk.VkDescriptorBufferInfo * len(handles))(
        *(vk.VkDescriptorBufferInfo(buffer=handle(vk.VkBuffer, b.buf), offset=0, range=VK_WHOLE_SIZE) for _, b in handles))
      if handles: vk.vkUpdateDescriptorSetWithTemplate(self.dev.device_res, dset, prog.update_template, ctypes.cast(infos, ctypes.c_void_p))
    else:
      binfo, iinfo, writes = [], [], []
      for slot_id, b in handles:
        if b.image:
          ii = vk.VkDescriptorImageInfo(imageView=handle(vk.VkImageView, b.view), imageLayout=vk.VK_IMAGE_LAYOUT_GENERAL)
          iinfo.append(ii)
          writes.append(vk.VkWriteDescriptorSet(sType=vk.VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, dstSet=dset, dstBinding=slot_id,
            descriptorCount=1, descriptorType=vk.VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, pImageInfo=ctypes.pointer(iinfo[-1])))
        else:
          bi = vk.VkDescriptorBufferInfo(buffer=handle(vk.VkBuffer, b.buf), offset=0, range=VK_WHOLE_SIZE)
          binfo.append(bi)
          writes.append(vk.VkWriteDescriptorSet(sType=vk.VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, dstSet=dset, dstBinding=slot_id,
            descriptorCount=1, descriptorType=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, pBufferInfo=ctypes.pointer(binfo[-1])))
      if writes: vk.vkUpdateDescriptorSets(self.dev.device_res, len(writes), (vk.VkWriteDescriptorSet * len(writes))(*writes), 0, None)
    slot.desc_cache[key] = dset; self.dev.stats["desc_sets"] += 1
    return dset

  def record(self, prog:'VulkanProgram', pc:bytes, handles:list[tuple[int, VulkanBuffer]], global_size:tuple[int, int, int],
             local_size:tuple[int, int, int], want_time:bool) -> tuple[VulkanSlot, int]|None:
    want_time = want_time and self.dev.timestamp_valid
    slot = self.open or self._acquire()
    if slot.records >= VK_MAX_RECORDS or slot.query_count + 2 > VK_MAX_TIMESTAMPS:
      self.flush(); slot = self._acquire()
    vk.vkCmdBindPipeline(slot.cmdbuf, vk.VK_PIPELINE_BIND_POINT_COMPUTE, prog.get_pipeline(local_size))
    if self.dev.push_descriptor:
      binfo, iinfo, writes = [], [], []
      for slot_id, b in handles:
        if b.image:
          ii = vk.VkDescriptorImageInfo(imageView=handle(vk.VkImageView, b.view), imageLayout=vk.VK_IMAGE_LAYOUT_GENERAL)
          iinfo.append(ii)
          writes.append(vk.VkWriteDescriptorSet(sType=vk.VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, dstSet=None, dstBinding=slot_id,
            descriptorCount=1, descriptorType=vk.VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, pImageInfo=ctypes.pointer(iinfo[-1])))
        else:
          bi = vk.VkDescriptorBufferInfo(buffer=handle(vk.VkBuffer, b.buf), offset=0, range=VK_WHOLE_SIZE)
          binfo.append(bi)
          writes.append(vk.VkWriteDescriptorSet(sType=vk.VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, dstSet=None, dstBinding=slot_id,
            descriptorCount=1, descriptorType=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, pBufferInfo=ctypes.pointer(binfo[-1])))
      if writes: self.dev.push_descriptor_fn(slot.cmdbuf, vk.VK_PIPELINE_BIND_POINT_COMPUTE, prog.pipeline_layout, 0,
                                             len(writes), (vk.VkWriteDescriptorSet * len(writes))(*writes))
    else:
      dset = self._desc_set(slot, prog, handles)
      vk.vkCmdBindDescriptorSets(slot.cmdbuf, vk.VK_PIPELINE_BIND_POINT_COMPUTE, prog.pipeline_layout, 0, 1,
                                 (vk.VkDescriptorSet * 1)(dset), 0, None)
    if prog.pc_size:
      vk.vkCmdPushConstants(slot.cmdbuf, prog.pipeline_layout, vk.VK_SHADER_STAGE_COMPUTE_BIT, 0, prog.pc_size,
                            (ctypes.c_ubyte * prog.pc_size).from_buffer_copy(pc))
    for slot_id, b in handles: prog.barrier(slot.cmdbuf, slot_id, b)
    q0 = slot.query_count
    if want_time: vk.vkCmdWriteTimestamp(slot.cmdbuf, vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, slot.query_pool, q0)
    vk.vkCmdDispatch(slot.cmdbuf, *global_size)
    if want_time:
      vk.vkCmdWriteTimestamp(slot.cmdbuf, vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, slot.query_pool, q0 + 1)
      slot.query_count += 2
    slot.records += 1; self.dev.stats["dispatch"] += 1
    return (slot, q0) if want_time else None

  def flush(self) -> VulkanSlot|None:
    slot = self.open
    if slot is None: return None
    mb = vk.VkMemoryBarrier(sType=vk.VK_STRUCTURE_TYPE_MEMORY_BARRIER, srcAccessMask=vk.VK_ACCESS_SHADER_WRITE_BIT | vk.VK_ACCESS_TRANSFER_WRITE_BIT,
                            dstAccessMask=vk.VK_ACCESS_HOST_READ_BIT)
    vk.vkCmdPipelineBarrier(slot.cmdbuf, vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, vk.VK_PIPELINE_STAGE_HOST_BIT, 0, 1, ctypes.byref(mb), 0, None, 0, None)
    check(vk.vkEndCommandBuffer(slot.cmdbuf))
    wait_sems = [self.dev.xfer_sem] if self.dev.xfer_sem_pending else []
    si = vk.VkSubmitInfo(sType=vk.VK_STRUCTURE_TYPE_SUBMIT_INFO, commandBufferCount=1, pCommandBuffers=(vk.VkCommandBuffer * 1)(slot.cmdbuf),
                         waitSemaphoreCount=len(wait_sems), pWaitSemaphores=(vk.VkSemaphore * len(wait_sems))(*wait_sems) if wait_sems else None,
                         pWaitDstStageMask=(vk.VkPipelineStageFlags * len(wait_sems))(*([vk.VK_PIPELINE_STAGE_ALL_COMMANDS_BIT] * len(wait_sems))) if wait_sems else None)
    check(vk.vkQueueSubmit(self.dev.queue, 1, ctypes.byref(si), slot.fence))
    self.dev.xfer_sem_pending = False
    self.submission_id += 1; slot.submission_id = self.submission_id
    self.dev.timeline_value += 1; self.dev.timeline.host.view(fmt='Q')[1] = self.dev.timeline_value
    self.pending.append(slot); self.open = None; self.dev.stats["submits"] += 1
    return slot

  def reclaim(self):
    keep = []
    for slot in self.pending:
      if vk.vkGetFenceStatus(self.dev.device_res, slot.fence) == vk.VK_SUCCESS: self.free.append(slot)
      else: keep.append(slot)
    self.pending = keep

  def consume_xfer(self):
    if not self.dev.xfer_sem_pending: return
    if self.open is not None: self.flush(); return
    si = vk.VkSubmitInfo(sType=vk.VK_STRUCTURE_TYPE_SUBMIT_INFO, waitSemaphoreCount=1,
                         pWaitSemaphores=(vk.VkSemaphore * 1)(self.dev.xfer_sem),
                         pWaitDstStageMask=(vk.VkPipelineStageFlags * 1)(vk.VK_PIPELINE_STAGE_ALL_COMMANDS_BIT))
    check(vk.vkQueueSubmit(self.dev.queue, 1, ctypes.byref(si), None)); self.dev.xfer_sem_pending = False

  def synchronize(self):
    self.flush(); self.consume_xfer()
    for slot in self.pending: check(vk.vkWaitForFences(self.dev.device_res, 1, (vk.VkFence * 1)(slot.fence), 1, int(self.dev.wait_timeout_ms * 1_000_000)))
    self.reclaim(); self.dev.timeline.host.view(fmt='Q')[0] = self.dev.timeline_value

  def wait(self, token:tuple[VulkanSlot, int]) -> float:
    slot, q = token
    self.flush()
    check(vk.vkWaitForFences(self.dev.device_res, 1, (vk.VkFence * 1)(slot.fence), 1, int(self.dev.wait_timeout_ms * 1_000_000)))
    data = (ctypes.c_uint64 * 2)()
    check(vk.vkGetQueryPoolResults(self.dev.device_res, slot.query_pool, q, 2, 16, data, 8,
                                   vk.VK_QUERY_RESULT_64_BIT | vk.VK_QUERY_RESULT_WAIT_BIT))
    return float(data[1] - data[0]) * self.dev.props_obj.limits.timestampPeriod / 1e9

class VulkanProgram(Program['VulkanDevice']):
  _uid = 0
  def __init__(self, dev:'VulkanDevice', obj:TinyELF, links=None):
    self.dev, self.name, self.signature, self.obj = dev, obj.name, obj.signature, obj
    VulkanProgram._uid += 1; self.uid = VulkanProgram._uid
    self.outs = set(getattr(obj, "outs", ()))
    self.slots = getattr(obj, "slots", ()) or tuple(range(len(self.signature)))
    self.boffs, self.soffs, self.pc_size = push_constant_layout(tuple((self.slots[i], a, dt) for i, (_, a, dt, _) in enumerate(self.signature)))
    if self.pc_size > dev.props_obj.limits.maxPushConstantsSize:
      raise RuntimeError(f"kernel needs {self.pc_size} bytes of push constants, the device allows {dev.props_obj.limits.maxPushConstantsSize}")
    code = (ctypes.c_uint32 * (len(obj.lib) // 4)).from_buffer_copy(obj.lib)
    smci = vk.VkShaderModuleCreateInfo(sType=vk.VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, codeSize=len(obj.lib), pCode=code)
    self.module = vk.VkShaderModule(); check(vk.vkCreateShaderModule(dev.device_res, ctypes.byref(smci), None, ctypes.byref(self.module)))
    self.globals = [(self.slots[i], a, dt) for i, (_, a, dt, _) in enumerate(self.signature) if a is not AddrSpace.ALU]
    self.image_slots = {self.slots[i] for i, (_, a, _, shape) in enumerate(self.signature) if a is not AddrSpace.ALU and is_image_shape(shape)}
    if not self.outs: self.outs = {slot for slot, _, _ in self.globals}
    layout_key = tuple((slot, slot in self.image_slots) for slot, _, _ in self.globals)
    self.desc_layout = dev.get_desc_layout(layout_key)
    pcr = vk.VkPushConstantRange(stageFlags=vk.VK_SHADER_STAGE_COMPUTE_BIT, offset=0, size=self.pc_size) if self.pc_size else None
    self.pipeline_layout = dev.get_pipeline_layout(layout_key, self.pc_size, self.desc_layout, pcr)
    self.update_template = None
    if dev.desc_update_template and not dev.push_descriptor and not self.image_slots:
      entries = (vk.VkDescriptorUpdateTemplateEntry * len(self.globals))(
        *(vk.VkDescriptorUpdateTemplateEntry(dstBinding=slot, dstArrayElement=0, descriptorCount=1,
                                             descriptorType=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                             offset=i * ctypes.sizeof(vk.VkDescriptorBufferInfo), stride=0)
          for i, (slot, _, _) in enumerate(self.globals)))
      dutci = vk.VkDescriptorUpdateTemplateCreateInfo(sType=vk.VK_STRUCTURE_TYPE_DESCRIPTOR_UPDATE_TEMPLATE_CREATE_INFO,
        descriptorUpdateEntryCount=len(self.globals), pDescriptorUpdateEntries=entries,
        templateType=vk.VK_DESCRIPTOR_UPDATE_TEMPLATE_TYPE_DESCRIPTOR_SET,
        descriptorSetLayout=self.desc_layout, pipelineBindPoint=vk.VK_PIPELINE_BIND_POINT_COMPUTE,
        pipelineLayout=self.pipeline_layout, set=0)
      self.update_template = vk.VkDescriptorUpdateTemplate()
      check(vk.vkCreateDescriptorUpdateTemplate(dev.device_res, ctypes.byref(dutci), None, ctypes.byref(self.update_template)))
    self.pipelines:dict[tuple[int, int, int], object] = {}

  def get_pipeline(self, local_size:tuple[int, int, int]):
    key = tuple(local_size)
    if (p := self.pipelines.get(key)) is not None: return p
    dev = self.dev
    layout_key = tuple((slot, slot in self.image_slots) for slot, _, _ in self.globals)
    entries = (vk.VkSpecializationMapEntry * 3)(
      vk.VkSpecializationMapEntry(constantID=0, offset=0, size=4),
      vk.VkSpecializationMapEntry(constantID=1, offset=4, size=4),
      vk.VkSpecializationMapEntry(constantID=2, offset=8, size=4))
    data = (ctypes.c_uint32 * 3)(*local_size)
    spec = vk.VkSpecializationInfo(mapEntryCount=3, pMapEntries=entries, dataSize=12, pData=ctypes.cast(data, ctypes.c_void_p))
    stage = vk.VkPipelineShaderStageCreateInfo(sType=vk.VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                                               stage=vk.VK_SHADER_STAGE_COMPUTE_BIT, module=self.module, pName=cstr(b"main"),
                                               pSpecializationInfo=ctypes.pointer(spec))
    pci = vk.VkComputePipelineCreateInfo(sType=vk.VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, stage=stage, layout=self.pipeline_layout)
    digest = hashlib.sha256(self.obj.lib + struct.pack("<4I", *local_size, self.pc_size) + repr(layout_key).encode() +
                            dev.caps.key().encode()).digest()
    if (pipeline := dev.pipeline_dict.get(digest)) is not None:
      self.pipelines[key] = pipeline; dev.stats["pipeline_hits"] += 1; return pipeline
    pipeline = vk.VkPipeline()
    check(vk.vkCreateComputePipelines(dev.device_res, dev.pipeline_cache, 1, ctypes.byref(pci), None, ctypes.byref(pipeline)))
    self.pipelines[key] = pipeline; dev.pipeline_dict[digest] = pipeline; dev.pipeline_dirty = True; dev.stats["pipelines"] += 1
    return pipeline

  def barrier(self, cmd, slot_id:int, b:VulkanBuffer):
    st, write = b.state, slot_id in self.outs
    dst = vk.VK_ACCESS_SHADER_READ_BIT | (vk.VK_ACCESS_SHADER_WRITE_BIT if write else 0)
    if st.access == dst and st.stage == vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT and (not b.image or b.layout == vk.VK_IMAGE_LAYOUT_GENERAL): return
    if b.image:
      ib = vk.VkImageMemoryBarrier(sType=vk.VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, srcAccessMask=st.access, dstAccessMask=dst,
        oldLayout=b.layout, newLayout=vk.VK_IMAGE_LAYOUT_GENERAL, srcQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED,
        dstQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED, image=handle(vk.VkImage, b.image),
        subresourceRange=vk.VkImageSubresourceRange(aspectMask=vk.VK_IMAGE_ASPECT_COLOR_BIT, baseMipLevel=0, levelCount=1,
                                                     baseArrayLayer=0, layerCount=1))
      vk.vkCmdPipelineBarrier(cmd, st.stage or vk.VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                              0, None, 0, None, 1, ctypes.byref(ib))
      b.layout = vk.VK_IMAGE_LAYOUT_GENERAL
      st.access, st.stage = dst, vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
      self.dev.stats["barriers"] += 1
      return
    mb = vk.VkBufferMemoryBarrier(sType=vk.VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, srcAccessMask=st.access, dstAccessMask=dst,
                                  srcQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED, dstQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED,
                                  buffer=handle(vk.VkBuffer, b.buf), offset=b.offset, size=b.size)
    vk.vkCmdPipelineBarrier(cmd, st.stage or vk.VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                            0, None, 1, ctypes.byref(mb), 0, None)
    st.access, st.stage = dst, vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    self.dev.stats["barriers"] += 1

  def __del__(self):
    try:
      if not hasattr(self, 'dev') or not hasattr(self.dev, 'device_res'): return
      self.dev.synchronize()
      if self.update_template is not None: vk.vkDestroyDescriptorUpdateTemplate(self.dev.device_res, self.update_template, None)
      vk.vkDestroyShaderModule(self.dev.device_res, self.module, None)
    except Exception: pass

  def __call__(self, *args, global_size:tuple[int, int, int]=(1, 1, 1), local_size:tuple[int, int, int]=(1, 1, 1),
               wait:bool=False, timeout:int|None=None, **kwargs) -> float|None:
    pc = bytearray(self.pc_size); handles:list[tuple[int, VulkanBuffer]] = []
    for i, (_, a, dt, _) in enumerate(self.signature):
      if a is AddrSpace.ALU:
        struct.pack_into({dtypes.float:'<f', dtypes.int32:'<i', dtypes.uint32:'<I', dtypes.bool:'<I', dtypes.int8:'<i', dtypes.uint8:'<I',
                          dtypes.int16:'<i', dtypes.uint16:'<I', dtypes.int64:'<q', dtypes.uint64:'<Q', dtypes.float64:'<d'}[dt], pc,
                          self.soffs[self.slots[i]], args[i])
      else:
        b:VulkanBuffer = args[i]
        assert dt.itemsize < 4 or b.offset % dt.itemsize == 0, f"unaligned buffer view for {dt}: offset {b.offset}"
        struct.pack_into('<I', pc, self.boffs[self.slots[i]], b.offset); handles.append((self.slots[i], b))
    token = self.dev.queue_impl.record(self, pc, handles, global_size, local_size, wait)
    if token is not None: return self.dev.queue_impl.wait(token)
    if wait:
      st = time.perf_counter(); self.dev.queue_impl.synchronize(); return time.perf_counter() - st
    return None

class VulkanDevice(Compiled):
  renderers = [VulkanCoopMatRenderer, VulkanRenderer]
  def __init__(self, device:str=""):
    self.stats = {k:0 for k in ("submits", "dispatch", "barriers", "desc_sets", "desc_pool_resets", "pipelines", "pipeline_hits", "blocks", "images", "transfers", "cache_saves")}
    self.blocks:list[VulkanBlock] = []
    self.pipeline_dirty = False
    self.pipeline_dict:dict[bytes, object] = {}
    self.desc_layouts:dict[tuple, object] = {}
    self.pipeline_layouts:dict[tuple, object] = {}
    self.xfer_sem = None
    self.xfer_sem_pending = False
    self.timeline_value = 0

    # instance
    app = vk.VkApplicationInfo(sType=vk.VK_STRUCTURE_TYPE_APPLICATION_INFO, apiVersion=VK_API_VERSION_1_1)
    inst_exts = self._instance_extensions()
    enable_inst = [e for e in ("VK_KHR_get_physical_device_properties2",) if e in inst_exts and VK_API_VERSION_1_1 == VK_API_VERSION_1_0]
    pp_inst = str_array(enable_inst)
    ici = vk.VkInstanceCreateInfo(sType=vk.VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, pApplicationInfo=ctypes.pointer(app),
                                  enabledExtensionCount=len(enable_inst), ppEnabledExtensionNames=pp_inst)
    self.instance = vk.VkInstance(); check(vk.vkCreateInstance(ctypes.byref(ici), None, ctypes.byref(self.instance)))
    count = ctypes.c_uint32(); check(vk.vkEnumeratePhysicalDevices(self.instance, ctypes.byref(count), None))
    if count.value == 0: raise RuntimeError("no Vulkan physical devices found")
    phys = (vk.VkPhysicalDevice * count.value)(); check(vk.vkEnumeratePhysicalDevices(self.instance, ctypes.byref(count), phys))
    props = []
    for p in phys:
      pr = vk.VkPhysicalDeviceProperties(); vk.vkGetPhysicalDeviceProperties(p, ctypes.byref(pr)); props.append(pr)
    want = getenv("VULKAN_DEVICE", "")
    names = [bytes(pr.deviceName).split(b"\0")[0].decode() for pr in props]
    if want.isdigit(): idx = int(want)
    elif want: idx = next(i for i, n in enumerate(names) if want.lower() in n.lower())
    else: idx = int(device.split(":")[1]) if ":" in device and device.split(":")[1].isdigit() else 0
    if idx >= count.value: raise RuntimeError(f"Vulkan device {idx} not found, have {names}")
    self.phys, self.props_obj = phys[idx], props[idx]
    self.device_name = names[idx]
    self.caps = detect_vulkan(self.phys)
    self.limits = self.props_obj.limits
    lim = self.caps.limits
    self.coopmat = (lim.get("coopmat_m", 0), lim.get("coopmat_n", 0), lim.get("coopmat_k", 0),
                    lim.get("coopmat_scope", 0), lim.get("coopmat_component_type", -1), lim.get("coopmat_acctype", -1)) \
                   if "coopmat_shape" in self.caps.features else None

    qcnt = ctypes.c_uint32(); vk.vkGetPhysicalDeviceQueueFamilyProperties(self.phys, ctypes.byref(qcnt), None)
    qfams = (vk.VkQueueFamilyProperties * qcnt.value)(); vk.vkGetPhysicalDeviceQueueFamilyProperties(self.phys, ctypes.byref(qcnt), qfams)
    self.queue_family = next((i for i, q in enumerate(qfams) if q.queueFlags & vk.VK_QUEUE_COMPUTE_BIT), None)
    if self.queue_family is None: raise RuntimeError(f"{self.device_name} has no compute queue")
    self.timestamp_valid = bool(qfams[self.queue_family].timestampValidBits)
    self.transfer_family = next((i for i, q in enumerate(qfams) if (q.queueFlags & vk.VK_QUEUE_TRANSFER_BIT) and i != self.queue_family), None)
    self.mem_props = vk.VkPhysicalDeviceMemoryProperties(); vk.vkGetPhysicalDeviceMemoryProperties(self.phys, ctypes.byref(self.mem_props))
    self.buffer_alignment = max(self.limits.minStorageBufferOffsetAlignment, self.limits.minMemoryMapAlignment, self.limits.nonCoherentAtomSize,
                                self.limits.bufferImageGranularity, 16)

    used_exts = [e for e in self.caps.extensions if e in {
      "VK_KHR_16bit_storage", "VK_KHR_8bit_storage", "VK_KHR_shader_float16_int8", "VK_KHR_shader_atomic_int64",
      "VK_KHR_buffer_device_address", "VK_EXT_descriptor_indexing", "VK_KHR_timeline_semaphore", "VK_KHR_maintenance4",
      "VK_EXT_subgroup_size_control", "VK_EXT_shader_atomic_float", "VK_KHR_cooperative_matrix", "VK_KHR_shader_clock",
      "VK_KHR_push_descriptor", "VK_KHR_descriptor_update_template", "VK_KHR_robustness2"}]
    self.enabled_extensions = set(used_exts)
    self.enabled_features = set(self.caps.features)
    if (getenv("VULKAN_DISABLE_PUSH_DESCRIPTOR", 0) or "moltenvk_push_descriptor_broken" in self.caps.quirks) and \
       "VK_KHR_push_descriptor" in used_exts:
      used_exts = [e for e in used_exts if e != "VK_KHR_push_descriptor"]
    self.push_descriptor = False
    self.desc_update_template = "VK_KHR_descriptor_update_template" in used_exts
    prio = (ctypes.c_float * 1)(1.0)
    qci = (vk.VkDeviceQueueCreateInfo * (2 if self.transfer_family is not None else 1))(
      vk.VkDeviceQueueCreateInfo(sType=vk.VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, queueFamilyIndex=self.queue_family, queueCount=1, pQueuePriorities=prio),
      *([vk.VkDeviceQueueCreateInfo(sType=vk.VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, queueFamilyIndex=self.transfer_family, queueCount=1, pQueuePriorities=prio)]
        if self.transfer_family is not None else []))
    f2, chain = self._feature_chain()
    dci = vk.VkDeviceCreateInfo(sType=vk.VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, pNext=ctypes.cast(ctypes.pointer(f2), ctypes.c_void_p),
                                queueCreateInfoCount=len(qci), pQueueCreateInfos=qci,
                                enabledExtensionCount=len(used_exts), ppEnabledExtensionNames=str_array(used_exts),
                                pEnabledFeatures=None)
    self.device_res = vk.VkDevice(); check(vk.vkCreateDevice(self.phys, ctypes.byref(dci), None, ctypes.byref(self.device_res)))
    if "VK_KHR_push_descriptor" in used_exts:
      p = vk.vkGetDeviceProcAddr(self.device_res, ctypes.c_char_p(b"vkCmdPushDescriptorSetKHR"))
      if p:
        self.push_descriptor = True
        self.push_descriptor_fn = ctypes.CFUNCTYPE(None, vk.VkCommandBuffer, vk.VkPipelineBindPoint, vk.VkPipelineLayout,
                                                   ctypes.c_uint32, ctypes.c_uint32, ctypes.POINTER(vk.VkWriteDescriptorSet))(p)
    self.queue = vk.VkQueue(); vk.vkGetDeviceQueue(self.device_res, self.queue_family, 0, ctypes.byref(self.queue))
    self.transfer_queue = None
    if self.transfer_family is not None:
      self.transfer_queue = vk.VkQueue(); vk.vkGetDeviceQueue(self.device_res, self.transfer_family, 0, ctypes.byref(self.transfer_queue))
      semci = vk.VkSemaphoreCreateInfo(sType=vk.VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO)
      self.xfer_sem = vk.VkSemaphore(); check(vk.vkCreateSemaphore(self.device_res, ctypes.byref(semci), None, ctypes.byref(self.xfer_sem)))
    cpci = vk.VkCommandPoolCreateInfo(sType=vk.VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
                                      flags=vk.VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, queueFamilyIndex=self.queue_family)
    self.cmd_pool = vk.VkCommandPool(); check(vk.vkCreateCommandPool(self.device_res, ctypes.byref(cpci), None, ctypes.byref(self.cmd_pool)))
    if self.transfer_family is not None:
      tpci = vk.VkCommandPoolCreateInfo(sType=vk.VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
                                        flags=vk.VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, queueFamilyIndex=self.transfer_family)
      self.transfer_cmd_pool = vk.VkCommandPool(); check(vk.vkCreateCommandPool(self.device_res, ctypes.byref(tpci), None, ctypes.byref(self.transfer_cmd_pool)))
    self.pipeline_cache = self._create_pipeline_cache()
    self.queue_impl = VulkanQueue(self)
    api = self.props_obj.apiVersion
    feats = [f for f in (("i64" if "shader_i64" in self.caps.features else ""), ("f64" if "shader_f64" in self.caps.features else "")) if f]
    arch = f"vulkan,{api >> 22}.{(api >> 12) & 0x3ff},wg={self.limits.maxComputeWorkGroupSize[0]}:{self.limits.maxComputeWorkGroupSize[1]}:{self.limits.maxComputeWorkGroupSize[2]}" \
           f",smem={self.limits.maxComputeSharedMemorySize},inv={self.limits.maxComputeWorkGroupInvocations}" + ("," + ",".join(feats) if feats else "") + \
           f",caps={self.caps.key().replace(',', '+').replace(';', ':')}"
    if (sg := self.caps.limits.get("subgroup_size")): arch += f",subgroup={sg}"
    if self.coopmat is not None:
      m, n, k, scope, ctype, acctype = self.coopmat
      arch += f",coopmat={m}x{n}x{k}x{scope}x{ctype}x{acctype}"
    super().__init__(device, VulkanAllocator(self), VulkanProgram, arch=arch, props={"device": self.device_name, "caps": self.caps})
    if DEBUG >= 1: print(f"VulkanDevice: {self.device_name} api {api >> 22}.{(api >> 12) & 0x3ff}, tier {self.caps.tier}, features {','.join(sorted(self.caps.features))}")

  def _instance_extensions(self) -> set[str]:
    n = ctypes.c_uint32()
    if vk.vkEnumerateInstanceExtensionProperties(None, ctypes.byref(n), None) != 0: return set()
    arr = (vk.VkExtensionProperties * n.value)()
    if vk.vkEnumerateInstanceExtensionProperties(None, ctypes.byref(n), arr) != 0: return set()
    return {bytes(e.extensionName).split(b"\0")[0].decode() for e in arr}

  def _feature_chain(self):
    caps, version = self.caps, self.caps.version
    f2 = vk.VkPhysicalDeviceFeatures2(sType=vk.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2)
    def setf(obj, name, value=True):
      if hasattr(obj, name): setattr(obj, name, 1 if value else 0)
    if "shader_i64" in caps.features: setf(f2.features, "shaderInt64")
    if "shader_f64" in caps.features: setf(f2.features, "shaderFloat64")
    structs = []
    if version >= (1, 1):
      s = vk.VkPhysicalDeviceVulkan11Features(sType=vk.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES)
      if "storage_buffer_16bit" in caps.features: setf(s, "storageBuffer16BitAccess"); setf(s, "uniformAndStorageBuffer16BitAccess")
      structs.append(s)
    if version >= (1, 2):
      s = vk.VkPhysicalDeviceVulkan12Features(sType=vk.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES)
      for feat, name in (("storage_buffer_8bit", "storageBuffer8BitAccess"), ("shader_f16", "shaderFloat16"), ("shader_i8", "shaderInt8"),
                         ("buffer_device_address", "bufferDeviceAddress"), ("descriptor_indexing", "descriptorIndexing"),
                         ("timeline_semaphore", "timelineSemaphore"), ("scalar_block_layout", "scalarBlockLayout"),
                         ("atomic_i64", "shaderBufferInt64Atomics")):
        if feat in caps.features: setf(s, name)
      structs.append(s)
    if version >= (1, 3):
      s = vk.VkPhysicalDeviceVulkan13Features(sType=vk.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES)
      for feat, name in (("maintenance4", "maintenance4"), ("subgroup_size_control", "subgroupSizeControl"), ("integer_dot_product", "shaderIntegerDotProduct")):
        if feat in caps.features: setf(s, name)
      structs.append(s)
    for ext, (sname, stype), feat, names in (
        ("VK_KHR_shader_atomic_int64", ("VkPhysicalDeviceShaderAtomicInt64Features", "VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_INT64_FEATURES"), "atomic_i64", ("shaderBufferInt64Atomics",)),
        ("VK_EXT_shader_atomic_float", ("VkPhysicalDeviceShaderAtomicFloatFeaturesEXT", "VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT"), "atomic_float", ("shaderBufferFloat32Atomics",)),
        ("VK_KHR_cooperative_matrix", ("VkPhysicalDeviceCooperativeMatrixFeaturesKHR", "VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR"), "cooperative_matrix", ("cooperativeMatrix",)),
        ("VK_KHR_shader_clock", ("VkPhysicalDeviceShaderClockFeaturesKHR", "VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CLOCK_FEATURES_KHR"), "shader_clock", ("shaderSubgroupClock",)),
        ("VK_EXT_subgroup_size_control", ("VkPhysicalDeviceSubgroupSizeControlFeatures", "VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES"), "subgroup_size_control", ("subgroupSizeControl",))):
      core = VK_FEATURES[feat].core
      if ext in self.caps.extensions and feat in caps.features and (core is None or version < core):
        s = getattr(vk, sname)(sType=getattr(vk, stype))
        for n in names: setf(s, n)
        structs.append(s)
    prev = f2
    for s in structs:
      prev.pNext = ctypes.cast(ctypes.pointer(s), ctypes.c_void_p); prev = s
    return f2, structs

  def find_memory_type(self, bits:int, kind:str) -> int:
    candidates = []
    for i in range(self.mem_props.memoryTypeCount):
      if not bits & (1 << i): continue
      flags = self.mem_props.memoryTypes[i].propertyFlags
      if kind == "host":
        if not (flags & vk.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT and flags & vk.VK_MEMORY_PROPERTY_HOST_COHERENT_BIT): continue
        score = (2 if flags & vk.VK_MEMORY_PROPERTY_HOST_CACHED_BIT else 0) + (1 if not flags & vk.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT else 0)
      else:
        if not flags & vk.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT: continue
        score = 2 if flags & vk.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT else 0
      candidates.append((score, i))
    if not candidates: raise MemoryError(f"no {kind} memory type for bits {bits:#x}")
    return max(candidates)[1]

  def get_desc_layout(self, key:tuple):
    if (l := self.desc_layouts.get(key)) is not None: return l
    bindings = (vk.VkDescriptorSetLayoutBinding * len(key))(
      *(vk.VkDescriptorSetLayoutBinding(binding=slot, descriptorCount=1, stageFlags=vk.VK_SHADER_STAGE_COMPUTE_BIT,
                                        descriptorType=vk.VK_DESCRIPTOR_TYPE_STORAGE_IMAGE if is_image else vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
        for slot, is_image in key))
    dslci = vk.VkDescriptorSetLayoutCreateInfo(sType=vk.VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, bindingCount=len(key), pBindings=bindings)
    layout = vk.VkDescriptorSetLayout(); check(vk.vkCreateDescriptorSetLayout(self.device_res, ctypes.byref(dslci), None, ctypes.byref(layout)))
    self.desc_layouts[key] = layout; return layout

  def get_pipeline_layout(self, key:tuple, pc_size:int, desc_layout, pcr):
    k = (key, pc_size)
    if (l := self.pipeline_layouts.get(k)) is not None: return l
    plci = vk.VkPipelineLayoutCreateInfo(sType=vk.VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, setLayoutCount=1,
                                         pSetLayouts=(vk.VkDescriptorSetLayout * 1)(desc_layout),
                                         pushConstantRangeCount=1 if pcr is not None else 0,
                                         pPushConstantRanges=ctypes.pointer(pcr) if pcr is not None else None)
    layout = vk.VkPipelineLayout(); check(vk.vkCreatePipelineLayout(self.device_res, ctypes.byref(plci), None, ctypes.byref(layout)))
    self.pipeline_layouts[k] = layout; return layout

  def _create_pipeline_cache(self):
    self.pipeline_cache_key = hashlib.sha256((self.caps.key() + self.device_name + bytes(self.props_obj.pipelineCacheUUID).hex()).encode()).hexdigest()
    data = diskcache_get(PIPELINE_CACHE_NAME, self.pipeline_cache_key)
    cache = vk.VkPipelineCache()
    if data:
      buf = (ctypes.c_ubyte * len(data)).from_buffer_copy(data)
      ci = vk.VkPipelineCacheCreateInfo(sType=vk.VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO, initialDataSize=len(data), pInitialData=ctypes.cast(buf, ctypes.c_void_p))
      if vk.vkCreatePipelineCache(self.device_res, ctypes.byref(ci), None, ctypes.byref(cache)) == 0: return cache
    ci = vk.VkPipelineCacheCreateInfo(sType=vk.VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO)
    check(vk.vkCreatePipelineCache(self.device_res, ctypes.byref(ci), None, ctypes.byref(cache))); return cache

  def save_pipeline_cache(self):
    if not self.pipeline_dirty: return
    size = ctypes.c_size_t(); check(vk.vkGetPipelineCacheData(self.device_res, self.pipeline_cache, ctypes.byref(size), None))
    if size.value:
      buf = (ctypes.c_ubyte * size.value)(); check(vk.vkGetPipelineCacheData(self.device_res, self.pipeline_cache, ctypes.byref(size), ctypes.cast(buf, ctypes.c_void_p)))
      diskcache_put(PIPELINE_CACHE_NAME, self.pipeline_cache_key, bytes(buf)); self.pipeline_dirty = False; self.stats["cache_saves"] += 1

  def image_transfer(self, staging:VulkanBuffer, img:VulkanBuffer, upload:bool):
    self.queue_impl.flush()
    ai = vk.VkCommandBufferAllocateInfo(sType=vk.VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, commandPool=self.cmd_pool,
                                        level=vk.VK_COMMAND_BUFFER_LEVEL_PRIMARY, commandBufferCount=1)
    cmd = vk.VkCommandBuffer(); check(vk.vkAllocateCommandBuffers(self.device_res, ctypes.byref(ai), ctypes.byref(cmd)))
    fi = vk.VkFenceCreateInfo(sType=vk.VK_STRUCTURE_TYPE_FENCE_CREATE_INFO)
    fence = vk.VkFence(); check(vk.vkCreateFence(self.device_res, ctypes.byref(fi), None, ctypes.byref(fence)))
    bi = vk.VkCommandBufferBeginInfo(sType=vk.VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, flags=vk.VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT)
    check(vk.vkBeginCommandBuffer(cmd, ctypes.byref(bi)))
    old_layout = img.layout
    sub = vk.VkImageSubresourceRange(aspectMask=vk.VK_IMAGE_ASPECT_COLOR_BIT, baseMipLevel=0, levelCount=1, baseArrayLayer=0, layerCount=1)
    def image_barrier(old:int, new:int, src_access:int, dst_access:int, src_stage:int, dst_stage:int):
      ib = vk.VkImageMemoryBarrier(sType=vk.VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, srcAccessMask=src_access, dstAccessMask=dst_access,
                                   oldLayout=old, newLayout=new, srcQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED,
                                   dstQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED, image=handle(vk.VkImage, img.image), subresourceRange=sub)
      vk.vkCmdPipelineBarrier(cmd, src_stage, dst_stage, 0, 0, None, 0, None, 1, ctypes.byref(ib))
    if upload:
      bb = vk.VkBufferMemoryBarrier(sType=vk.VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, srcAccessMask=vk.VK_ACCESS_HOST_WRITE_BIT,
                                    dstAccessMask=vk.VK_ACCESS_TRANSFER_READ_BIT, srcQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED,
                                    dstQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED, buffer=handle(vk.VkBuffer, staging.buf), offset=0, size=VK_WHOLE_SIZE)
      vk.vkCmdPipelineBarrier(cmd, vk.VK_PIPELINE_STAGE_HOST_BIT, vk.VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, None, 1, ctypes.byref(bb), 0, None)
      src_access = 0 if old_layout == vk.VK_IMAGE_LAYOUT_UNDEFINED else vk.VK_ACCESS_SHADER_WRITE_BIT | vk.VK_ACCESS_TRANSFER_WRITE_BIT
      src_stage = vk.VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT if old_layout == vk.VK_IMAGE_LAYOUT_UNDEFINED else vk.VK_PIPELINE_STAGE_ALL_COMMANDS_BIT
      image_barrier(old_layout, vk.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, src_access, vk.VK_ACCESS_TRANSFER_WRITE_BIT,
                    src_stage, vk.VK_PIPELINE_STAGE_TRANSFER_BIT)
      region = vk.VkBufferImageCopy(bufferOffset=0, bufferRowLength=0, bufferImageHeight=0,
        imageSubresource=vk.VkImageSubresourceLayers(aspectMask=vk.VK_IMAGE_ASPECT_COLOR_BIT, mipLevel=0, baseArrayLayer=0, layerCount=1),
        imageOffset=vk.VkOffset3D(x=0, y=0, z=0), imageExtent=vk.VkExtent3D(width=img.width, height=img.height, depth=1))
      vk.vkCmdCopyBufferToImage(cmd, handle(vk.VkBuffer, staging.buf), handle(vk.VkImage, img.image),
                                vk.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, ctypes.byref(region))
      image_barrier(vk.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, vk.VK_IMAGE_LAYOUT_GENERAL, vk.VK_ACCESS_TRANSFER_WRITE_BIT,
                    vk.VK_ACCESS_SHADER_READ_BIT | vk.VK_ACCESS_SHADER_WRITE_BIT, vk.VK_PIPELINE_STAGE_TRANSFER_BIT,
                    vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT)
    else:
      image_barrier(old_layout, vk.VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, vk.VK_ACCESS_SHADER_WRITE_BIT, vk.VK_ACCESS_TRANSFER_READ_BIT,
                    vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, vk.VK_PIPELINE_STAGE_TRANSFER_BIT)
      region = vk.VkBufferImageCopy(bufferOffset=0, bufferRowLength=0, bufferImageHeight=0,
        imageSubresource=vk.VkImageSubresourceLayers(aspectMask=vk.VK_IMAGE_ASPECT_COLOR_BIT, mipLevel=0, baseArrayLayer=0, layerCount=1),
        imageOffset=vk.VkOffset3D(x=0, y=0, z=0), imageExtent=vk.VkExtent3D(width=img.width, height=img.height, depth=1))
      vk.vkCmdCopyImageToBuffer(cmd, handle(vk.VkImage, img.image), vk.VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                handle(vk.VkBuffer, staging.buf), 1, ctypes.byref(region))
      bb = vk.VkBufferMemoryBarrier(sType=vk.VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, srcAccessMask=vk.VK_ACCESS_TRANSFER_WRITE_BIT,
                                    dstAccessMask=vk.VK_ACCESS_HOST_READ_BIT, srcQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED,
                                    dstQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED, buffer=handle(vk.VkBuffer, staging.buf), offset=0, size=VK_WHOLE_SIZE)
      vk.vkCmdPipelineBarrier(cmd, vk.VK_PIPELINE_STAGE_TRANSFER_BIT, vk.VK_PIPELINE_STAGE_HOST_BIT, 0, 0, None, 1, ctypes.byref(bb), 0, None)
      image_barrier(vk.VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, vk.VK_IMAGE_LAYOUT_GENERAL, vk.VK_ACCESS_TRANSFER_READ_BIT,
                    vk.VK_ACCESS_SHADER_READ_BIT | vk.VK_ACCESS_SHADER_WRITE_BIT, vk.VK_PIPELINE_STAGE_TRANSFER_BIT,
                    vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT)
    img.layout = vk.VK_IMAGE_LAYOUT_GENERAL
    img.state.access = vk.VK_ACCESS_SHADER_READ_BIT | vk.VK_ACCESS_SHADER_WRITE_BIT
    img.state.stage = vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    check(vk.vkEndCommandBuffer(cmd))
    si = vk.VkSubmitInfo(sType=vk.VK_STRUCTURE_TYPE_SUBMIT_INFO, commandBufferCount=1, pCommandBuffers=(vk.VkCommandBuffer * 1)(cmd))
    check(vk.vkQueueSubmit(self.queue, 1, ctypes.byref(si), fence))
    check(vk.vkWaitForFences(self.device_res, 1, (vk.VkFence * 1)(fence), 1, int(self.wait_timeout_ms * 1_000_000)))
    vk.vkDestroyFence(self.device_res, fence, None)
    vk.vkFreeCommandBuffers(self.device_res, self.cmd_pool, 1, (vk.VkCommandBuffer * 1)(cmd))

  def transfer_copy(self, src:VulkanBuffer, dst:VulkanBuffer):
    size = min(src.size, dst.size)
    if size == 0: return
    self.queue_impl.consume_xfer()
    use_xfer = self.transfer_queue is not None
    pool = self.transfer_cmd_pool if use_xfer else self.cmd_pool
    ai = vk.VkCommandBufferAllocateInfo(sType=vk.VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, commandPool=pool,
                                        level=vk.VK_COMMAND_BUFFER_LEVEL_PRIMARY, commandBufferCount=1)
    cmd = vk.VkCommandBuffer(); check(vk.vkAllocateCommandBuffers(self.device_res, ctypes.byref(ai), ctypes.byref(cmd)))
    fi = vk.VkFenceCreateInfo(sType=vk.VK_STRUCTURE_TYPE_FENCE_CREATE_INFO); fence = vk.VkFence()
    check(vk.vkCreateFence(self.device_res, ctypes.byref(fi), None, ctypes.byref(fence)))
    bi = vk.VkCommandBufferBeginInfo(sType=vk.VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, flags=vk.VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT)
    check(vk.vkBeginCommandBuffer(cmd, ctypes.byref(bi)))
    region = vk.VkBufferCopy(srcOffset=src.offset, dstOffset=dst.offset, size=size)
    vk.vkCmdCopyBuffer(cmd, handle(vk.VkBuffer, src.buf), handle(vk.VkBuffer, dst.buf), 1, ctypes.byref(region))
    mb = vk.VkBufferMemoryBarrier(sType=vk.VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, srcAccessMask=vk.VK_ACCESS_TRANSFER_WRITE_BIT,
                                  dstAccessMask=vk.VK_ACCESS_SHADER_READ_BIT | vk.VK_ACCESS_TRANSFER_READ_BIT, srcQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED,
                                  dstQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED, buffer=handle(vk.VkBuffer, dst.buf), offset=dst.offset, size=size)
    vk.vkCmdPipelineBarrier(cmd, vk.VK_PIPELINE_STAGE_TRANSFER_BIT, vk.VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, None, 1, ctypes.byref(mb), 0, None)
    check(vk.vkEndCommandBuffer(cmd))
    si = vk.VkSubmitInfo(sType=vk.VK_STRUCTURE_TYPE_SUBMIT_INFO, commandBufferCount=1, pCommandBuffers=(vk.VkCommandBuffer * 1)(cmd),
                         signalSemaphoreCount=1 if use_xfer and self.xfer_sem is not None else 0,
                         pSignalSemaphores=(vk.VkSemaphore * 1)(self.xfer_sem) if use_xfer and self.xfer_sem is not None else None)
    check(vk.vkQueueSubmit(self.transfer_queue if use_xfer else self.queue, 1, ctypes.byref(si), fence))
    check(vk.vkWaitForFences(self.device_res, 1, (vk.VkFence * 1)(fence), 1, int(self.wait_timeout_ms * 1_000_000)))
    vk.vkDestroyFence(self.device_res, fence, None); vk.vkFreeCommandBuffers(self.device_res, pool, 1, (vk.VkCommandBuffer * 1)(cmd))
    if use_xfer and self.xfer_sem is not None: self.xfer_sem_pending = True
    self.stats["transfers"] += 1

  def synchronize(self, timeout:int|None=None): self.queue_impl.synchronize(); self.save_pipeline_cache()
  def finalize(self):
    self.synchronize(); self.save_pipeline_cache()
    for p in self.pipeline_dict.values():
      try: vk.vkDestroyPipeline(self.device_res, p, None)
      except Exception: pass
    self.pipeline_dict.clear()
  def count(self) -> int: return 1
