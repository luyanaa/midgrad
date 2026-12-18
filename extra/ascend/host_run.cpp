#include <cstdio>
#include <cstdint>
#include <fstream>
#include <vector>
#include "runtime/rt.h"

int main() {
  std::ifstream f("vec_add.o", std::ios::binary | std::ios::ate);
  std::vector<char> elf(f.tellg());
  f.seekg(0);
  f.read(elf.data(), elf.size());

  rtSetDevice(0);
  rtStream_t stream = nullptr;
  rtStreamCreate(&stream, 0);

  rtDevBinary_t bin{};
  bin.magic = RT_DEV_BINARY_MAGIC_ELF_AIVEC;  // AARF: the runtime is told this is vector-core code
  bin.version = 0;
  bin.data = elf.data();
  bin.length = elf.size();

  void* bin_handle = nullptr;
  rtDevBinaryRegister(&bin, &bin_handle);

  static int stub_func = 0;
  rtFunctionRegister(bin_handle, &stub_func, "vec_add_kernel",
                     (void*)"vec_add_kernel", 0);

  const size_t bytes = 128 * sizeof(uint16_t);
  std::vector<uint16_t> h_x(128, 0x3c00);
  std::vector<uint16_t> h_y(128, 0x4000);
  std::vector<uint16_t> h_z(128, 0);

  void *d_x, *d_y, *d_z;
  rtMalloc(&d_x, bytes, RT_MEMORY_HBM, 0);
  rtMalloc(&d_y, bytes, RT_MEMORY_HBM, 0);
  rtMalloc(&d_z, bytes, RT_MEMORY_HBM, 0);
  rtMemcpy(d_x, bytes, h_x.data(), bytes, RT_MEMCPY_HOST_TO_DEVICE);
  rtMemcpy(d_y, bytes, h_y.data(), bytes, RT_MEMCPY_HOST_TO_DEVICE);

  void* args[3] = {d_x, d_y, d_z};
  rtKernelLaunch(&stub_func, 1, args, sizeof(args), nullptr, stream);
  rtStreamSynchronize(stream);

  rtMemcpy(h_z.data(), bytes, d_z, bytes, RT_MEMCPY_DEVICE_TO_HOST);
  printf("z[0]=0x%04x, z[127]=0x%04x (expect 0x4200)\n", h_z[0], h_z[127]);
  return 0;
}
