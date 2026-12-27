// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — L0 Ranges of addresses with card memory and pinned CPU RAM side by side.
//
// The driver maps memory of either kind behind reserved addresses, so a kernel reads a row in CPU RAM with the same
// load as one on the card, and several ranges can show the same memory. The driver's symbols come from libcuda.so.1 at
// run time, as in sm_partition.cpp.
#include "runtime/internal.hpp"

#include <cuda.h>
#include <dlfcn.h>

#include <algorithm>
#include <cstdint>
#include <map>
#include <mutex>
#include <type_traits>
#include <vector>

namespace {

struct Driver {
  bool ready = false;
  decltype(&cuCtxGetDevice) current = nullptr;
  decltype(&cuDeviceGetAttribute) attribute = nullptr;
  decltype(&cuGetErrorString) error_string = nullptr;
  decltype(&cuMemGetAllocationGranularity) granularity = nullptr;
  decltype(&cuMemAddressReserve) reserve = nullptr;
  decltype(&cuMemAddressFree) free_addresses = nullptr;
  decltype(&cuMemCreate) create = nullptr;
  decltype(&cuMemRelease) release = nullptr;
  decltype(&cuMemMap) map = nullptr;
  decltype(&cuMemUnmap) unmap = nullptr;
  decltype(&cuMemSetAccess) set_access = nullptr;
  decltype(&cuMemRetainAllocationHandle) retain = nullptr;
};

const Driver& driver() {
  static const Driver api = [] {
    Driver d;
    void* lib = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (lib == nullptr) return d;
    const auto load = [&](const char* name, auto& fn) {
      fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(dlsym(lib, name));
      return fn != nullptr;
    };
    d.ready = load("cuCtxGetDevice", d.current) && load("cuDeviceGetAttribute", d.attribute) &&
              load("cuGetErrorString", d.error_string) &&
              load("cuMemGetAllocationGranularity", d.granularity) && load("cuMemAddressReserve", d.reserve) &&
              load("cuMemAddressFree", d.free_addresses) && load("cuMemCreate", d.create) &&
              load("cuMemRelease", d.release) && load("cuMemMap", d.map) && load("cuMemUnmap", d.unmap) &&
              load("cuMemSetAccess", d.set_access) && load("cuMemRetainAllocationHandle", d.retain);
    return d;
  }();
  return api;
}

struct Mapped {
  size_t offset, nbytes;
  bool in_ram;
};

struct Range {
  size_t bytes = 0;
  std::vector<Mapped> parts;
};

std::mutex g_lock;
std::map<uintptr_t, Range> g_ranges;  // by their first address

OnecatStatus check_driver(CUresult err, const char* what) {
  if (err == CUDA_SUCCESS) return ONECAT_OK;
  const char* text = nullptr;
  (void)driver().error_string(err, &text);
  onecat::detail::set_last_error("onecat_vram_alloc_mapped: %s: %s", what, text != nullptr ? text : "unknown error");
  return err == CUDA_ERROR_OUT_OF_MEMORY ? ONECAT_ERR_OOM : ONECAT_ERR_CUDA;
}

#define ONECAT_DRIVER_CHECK(call)                                    \
  do {                                                               \
    const OnecatStatus onecat_st_ = check_driver((call), #call);     \
    if (onecat_st_ != ONECAT_OK) return onecat_st_;                  \
  } while (0)

CUmemAllocationProp kind_of(CUdevice dev, bool in_ram) {
  CUmemAllocationProp prop{};
  prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  if (in_ram) {
    int node = 0;
    (void)driver().attribute(&node, CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID, dev);
    prop.location.type = CU_MEM_LOCATION_TYPE_HOST_NUMA;
    prop.location.id = std::max(node, 0);
  } else {
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = dev;
  }
  return prop;
}

// The granule that fits both kinds of memory, 0 if CPU RAM cannot be mapped.
OnecatStatus granule_of(CUdevice dev, size_t* out) {
  const Driver& d = driver();
  int maps = 0, maps_ram = 0;
  *out = 0;
  if (d.attribute(&maps, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, dev) != CUDA_SUCCESS ||
      d.attribute(&maps_ram, CU_DEVICE_ATTRIBUTE_HOST_NUMA_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, dev) != CUDA_SUCCESS ||
      maps == 0 || maps_ram == 0) {
    return ONECAT_OK;
  }
  size_t both = 1;
  for (const bool in_ram : {false, true}) {
    const CUmemAllocationProp prop = kind_of(dev, in_ram);
    size_t own = 0;
    ONECAT_DRIVER_CHECK(d.granularity(&own, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
    both = std::max(both, own);
  }
  *out = both;
  return ONECAT_OK;
}

// The part of a range that starts at an address.
bool part_at(const void* address, Mapped* out) {
  const uintptr_t at = reinterpret_cast<uintptr_t>(address);
  const std::lock_guard<std::mutex> hold(g_lock);
  auto range = g_ranges.upper_bound(at);
  if (range == g_ranges.begin()) return false;
  --range;
  for (const Mapped& part : range->second.parts) {
    if (at - range->first != part.offset) continue;
    *out = part;
    return true;
  }
  return false;
}

OnecatStatus map_part(CUdevice dev, CUdeviceptr base, const OnecatMappedPart& part, Range* range) {
  const Driver& d = driver();
  Mapped to{part.offset, part.nbytes, part.in_ram != 0};
  CUmemGenericAllocationHandle handle = 0;
  if (part.same_as != nullptr) {
    Mapped from{};
    if (!part_at(part.same_as, &from) || from.nbytes != part.nbytes) {
      onecat::detail::set_last_error("onecat_vram_alloc_mapped: no part of a range has the %zu bytes to show again",
                                     part.nbytes);
      return ONECAT_ERR_INVALID_ARG;
    }
    to.in_ram = from.in_ram;
    ONECAT_DRIVER_CHECK(d.retain(&handle, const_cast<void*>(part.same_as)));
  } else {
    const CUmemAllocationProp prop = kind_of(dev, to.in_ram);
    ONECAT_DRIVER_CHECK(d.create(&handle, part.nbytes, &prop, 0));
  }
  // The driver maps memory from its first byte on, so another range can only show all of it.
  const CUresult mapped = d.map(base + part.offset, part.nbytes, 0, handle, 0);
  // The memory lives as long as it is mapped.
  (void)d.release(handle);
  ONECAT_DRIVER_CHECK(mapped);
  range->parts.push_back(to);
  // The copy functions may let the CPU move what lies in RAM on both sides.
  CUmemAccessDesc access[2]{};
  access[0].location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  access[0].location.id = dev;
  access[1].location.type = CU_MEM_LOCATION_TYPE_HOST;
  access[0].flags = access[1].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  ONECAT_DRIVER_CHECK(d.set_access(base + part.offset, part.nbytes, access, to.in_ram ? 2 : 1));
  return ONECAT_OK;
}

void give_back(CUdeviceptr base, const Range& range) {
  const Driver& d = driver();
  for (const Mapped& part : range.parts) (void)d.unmap(base + part.offset, part.nbytes);
  (void)d.free_addresses(base, range.bytes);
}

}  // namespace

namespace onecat::detail {

bool free_mapped(void* ptr) noexcept {
  Range range;
  {
    const std::lock_guard<std::mutex> hold(g_lock);
    const auto at = g_ranges.find(reinterpret_cast<uintptr_t>(ptr));
    if (at == g_ranges.end()) return false;
    range = std::move(at->second);
    g_ranges.erase(at);
  }
  // Unlike cudaFree, unmapping does not wait for kernels that still use the memory.
  (void)cudaDeviceSynchronize();
  give_back(reinterpret_cast<CUdeviceptr>(ptr), range);
  return true;
}

}  // namespace onecat::detail

extern "C" {

OnecatStatus onecat_vram_mapped_granule(OnecatSession sess, size_t* out_granule) {
  if (!sess || !out_granule) {
    onecat::detail::set_last_error("onecat_vram_mapped_granule: sess or out_granule is NULL");
    return ONECAT_ERR_INVALID_ARG;
  }
  *out_granule = 0;
  if (!driver().ready) return ONECAT_OK;
  onecat::detail::ScopedDevice sd(onecat::detail::unwrap_device(sess));
  ONECAT_CUDA_CHECK(sd.err);
  CUdevice dev = 0;
  ONECAT_DRIVER_CHECK(driver().current(&dev));
  return granule_of(dev, out_granule);
}

OnecatStatus onecat_vram_alloc_mapped(OnecatSession sess, const OnecatMappedPart* parts, int32_t num_parts,
                                      size_t nbytes, void** out_ptr) {
  size_t granule = 0;
  if (!out_ptr || !parts || num_parts <= 0) {
    onecat::detail::set_last_error("onecat_vram_alloc_mapped: parts or out_ptr is NULL");
    return ONECAT_ERR_INVALID_ARG;
  }
  *out_ptr = nullptr;
  if (const OnecatStatus st = onecat_vram_mapped_granule(sess, &granule); st != ONECAT_OK) return st;
  if (granule == 0) {
    onecat::detail::set_last_error("onecat_vram_alloc_mapped: the driver cannot map CPU RAM for this card");
    return ONECAT_ERR_UNSUPPORTED;
  }
  size_t end = 0;
  for (int32_t i = 0; i < num_parts; ++i) {
    const OnecatMappedPart& p = parts[i];
    if (p.offset % granule != 0 || p.nbytes % granule != 0 || p.nbytes == 0 || p.offset < end ||
        p.offset > nbytes || p.nbytes > nbytes - p.offset) {
      onecat::detail::set_last_error(
          "onecat_vram_alloc_mapped: part %d (%zu bytes at %zu) must come behind the one before it, inside of %zu "
          "bytes, in units of %zu",
          i, p.nbytes, p.offset, nbytes, granule);
      return ONECAT_ERR_INVALID_ARG;
    }
    end = p.offset + p.nbytes;
  }
  const Driver& d = driver();
  onecat::detail::ScopedDevice sd(onecat::detail::unwrap_device(sess));
  ONECAT_CUDA_CHECK(sd.err);
  CUdevice dev = 0;
  ONECAT_DRIVER_CHECK(d.current(&dev));
  Range range;
  range.bytes = (nbytes + granule - 1) / granule * granule;
  CUdeviceptr base = 0;
  ONECAT_DRIVER_CHECK(d.reserve(&base, range.bytes, 0, 0, 0));
  for (int32_t i = 0; i < num_parts; ++i) {
    if (const OnecatStatus st = map_part(dev, base, parts[i], &range); st != ONECAT_OK) {
      give_back(base, range);
      return st;
    }
  }
  *out_ptr = reinterpret_cast<void*>(base);
  const std::lock_guard<std::mutex> hold(g_lock);
  g_ranges.emplace(static_cast<uintptr_t>(base), std::move(range));
  return ONECAT_OK;
}

}  // extern "C"
