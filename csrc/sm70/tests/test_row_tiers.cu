// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — Context rows that lie in CPU RAM: ranges of addresses over both kinds of memory, and the sparse MLA
// over rows in RAM, read directly, through the cache on the card or through a mirror. Whatever a list names must hold
// the same bits as the row of a second bank that lies on the card as a whole.

#include "onecat/ops_attention_mla.h"
#include "onecat/runtime.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

constexpr int kRow = 576, kBlock = 16, kSeqs = 2, kHeads = 16, kTopK = 2048;
constexpr int kFine = 64, kFineRing = 160, kFineLast = 128, kFineSlot = kFine + kFineRing;  // rows in 8 bits
constexpr int kGroups = 2, kLayers = 5;                        // layers 0..2 are a group, 3 and 4 another
constexpr int kContext = 6000, kBlocks = kContext / kBlock;    // of each sequence
constexpr int kCardBlocks = 200, kRamBlocks = kSeqs * kBlocks - kCardBlocks;
constexpr int kStride = 262144;                                // a granule of the scales, the smallest array
constexpr int kPlaces = kStride, kMirror = 2 * kStride, kRam = 3 * kStride;  // first rows
constexpr int kSets = 256;

void ok(bool good, const char* what) {
  if (good) return;
  std::fprintf(stderr, "FAIL %s (%s)\n", what, onecat_last_error());
  std::exit(1);
}

uint64_t state = 88172645463325252ull;
uint64_t rnd() {
  state ^= state << 13;
  state ^= state >> 7;
  state ^= state << 17;
  return state;
}

std::vector<uint16_t> halves(size_t n, float size) {
  std::vector<uint16_t> v(n);
  for (uint16_t& x : v) {
    const __half h = __float2half((static_cast<float>(rnd() % 20001) * 1e-4f - 1.0f) * size);
    std::memcpy(&x, &h, 2);
  }
  return v;
}

struct Pool {
  OnecatSession sess;
  std::vector<void*> all;
  ~Pool() {
    for (void* p : all) onecat_vram_free(sess, p);
  }
  template <class T>
  T* gpu(size_t n) {
    void* p = nullptr;
    ok(onecat_vram_alloc(sess, n * sizeof(T), &p) == ONECAT_OK && cudaMemset(p, 0, n * sizeof(T)) == cudaSuccess, "alloc");
    all.push_back(p);
    return static_cast<T*>(p);
  }
  template <class T>
  T* upload(const std::vector<T>& src) {
    T* const dst = gpu<T>(src.size());
    ok(cudaMemcpy(dst, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice) == cudaSuccess &&
           cudaDeviceSynchronize() == cudaSuccess,
       "upload");
    return dst;
  }
  uint8_t* mapped(const std::vector<OnecatMappedPart>& parts, size_t nbytes) {
    void* p = nullptr;
    ok(onecat_vram_alloc_mapped(sess, parts.data(), static_cast<int32_t>(parts.size()), nbytes, &p) == ONECAT_OK, "range");
    all.push_back(p);
    return static_cast<uint8_t*>(p);
  }
};

template <class T>
std::vector<T> download(const T* src, size_t n) {
  std::vector<T> v(n);
  ok(cudaDeviceSynchronize() == cudaSuccess && cudaMemcpy(v.data(), src, n * sizeof(T), cudaMemcpyDefault) == cudaSuccess,
     "download");
  return v;
}

size_t free_bytes() {
  size_t free = 0, total = 0;
  ok(cudaDeviceSynchronize() == cudaSuccess && cudaMemGetInfo(&free, &total) == cudaSuccess, "free memory");
  return free;
}

OnecatMappedPart part(size_t offset, size_t nbytes, bool in_ram, const void* same_as = nullptr) {
  OnecatMappedPart p{};
  p.offset = offset;
  p.nbytes = nbytes;
  p.same_as = same_as;
  p.in_ram = in_ram ? 1 : 0;
  return p;
}

// Card memory, memory of another range and CPU RAM behind one pointer.
void ranges(OnecatSession sess, size_t g) {
  const size_t before = free_bytes();
  void *pool = nullptr, *range = nullptr;
  const std::vector<OnecatMappedPart> own{part(0, g, false), part(g, 2 * g, false), part(3 * g, g, false)};
  ok(onecat_vram_alloc_mapped(sess, own.data(), 3, 4 * g, &pool) == ONECAT_OK, "pool");
  uint8_t* const shared = static_cast<uint8_t*>(pool);
  const std::vector<OnecatMappedPart> parts{part(0, g, false), part(2 * g, 2 * g, false, shared + g), part(6 * g, 3 * g, true)};
  ok(onecat_vram_alloc_mapped(sess, parts.data(), 3, 10 * g, &range) == ONECAT_OK, "range of three parts");
  uint8_t* const at = static_cast<uint8_t*>(range);
  ok(before - free_bytes() < 7 * g, "the shared part takes no memory of its own");

  std::vector<uint32_t> numbers(3 * g / 4);
  for (size_t i = 0; i < numbers.size(); ++i) numbers[i] = static_cast<uint32_t>(i * 2654435761u);
  ok(cudaMemcpy(shared, numbers.data(), 3 * g, cudaMemcpyHostToDevice) == cudaSuccess, "write to the pool");
  std::vector<uint32_t> got = download(reinterpret_cast<uint32_t*>(at + 2 * g), g / 2);
  ok(std::equal(got.begin(), got.end(), numbers.begin() + g / 4), "the range shows the pool's memory");
  ok(cudaMemcpy(at + 6 * g, shared, 3 * g, cudaMemcpyDeviceToDevice) == cudaSuccess, "copy to RAM");
  ok(cudaDeviceSynchronize() == cudaSuccess, "sync");
  ok(std::memcmp(at + 6 * g, numbers.data(), 3 * g) == 0, "the CPU reads the part in RAM");
  // A second range over the first one's shared part, then everything goes in an odd order.
  void* again = nullptr;
  const OnecatMappedPart tail = part(g, 2 * g, false, at + 2 * g);
  ok(onecat_vram_alloc_mapped(sess, &tail, 1, 3 * g, &again) == ONECAT_OK, "range over a range");
  onecat_vram_free(sess, pool);
  onecat_vram_free(sess, range);
  got = download(reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(again) + g), g / 2);
  ok(std::equal(got.begin(), got.end(), numbers.begin() + g / 4), "memory lives as long as a range shows it");
  const auto refused = [&](std::vector<OnecatMappedPart> bad, size_t nbytes) {
    void* p = nullptr;
    return onecat_vram_alloc_mapped(sess, bad.data(), static_cast<int32_t>(bad.size()), nbytes, &p) ==
               ONECAT_ERR_INVALID_ARG && p == nullptr;
  };
  ok(refused({part(g / 2, g, false)}, 4 * g) && refused({part(0, 0, false)}, 4 * g) && refused({part(4 * g, g, false)}, 4 * g) &&
         refused({part(0, 2 * g, false), part(g, g, true)}, 4 * g) && refused({part(0, g, false, numbers.data())}, 4 * g) &&
         refused({part(0, g, false, static_cast<uint8_t*>(again) + g)}, 4 * g) &&
         refused({part(0, g, false, static_cast<uint8_t*>(again) + 2 * g)}, 4 * g),
     "parts that make no sense are refused");
  onecat_vram_free(sess, again);
  ok(free_bytes() + g > before, "all memory is back");
  std::printf("  ranges of addresses: granule %zu KiB\n", g >> 10);
}

struct Bank {
  uint8_t *latent, *rotary, *scales;
  template <class Desc>
  void fill(Desc& d) const {
    d.latent_u4 = latent;
    d.rotary_u8 = rotary;
    d.scales_fp32 = reinterpret_cast<float*>(scales);
  }
  uint8_t* array(int i) const { return i == 0 ? latent : i == 1 ? rotary : scales; }
};
constexpr int kBytes[3] = {256, 64, 8};

struct Rows {
  std::vector<uint8_t> of[3];  // rows of a bank in the order they were asked for
  bool operator==(const Rows& o) const { return of[0] == o.of[0] && of[1] == o.of[1] && of[2] == o.of[2]; }
};

__global__ void gather_kernel(const uint8_t* from, const int32_t* rows, uint8_t* to, int bytes, int n) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < static_cast<int64_t>(n) * bytes / 8) {
    const int words = bytes / 8;
    reinterpret_cast<uint2*>(to)[i] = reinterpret_cast<const uint2*>(from + static_cast<int64_t>(rows[i / words]) * bytes)[i % words];
  }
}

struct Test {
  Pool pool;
  OnecatStream stream;
  std::vector<Bank> tiered, plain;
  std::vector<int32_t> table, slots{1, 0};
  const int32_t *d_table, *d_slots;
  uint16_t* norm;
  float* inv_freq;
  OnecatMlaSparseTiers tiers{};

  Test(OnecatSession sess, size_t granule) : pool{sess, {}}, stream(onecat_session_compute_stream(sess)) {
    // Blocks of both sequences in a random order: a part of each is in RAM.
    for (int i = 0; i < kSeqs * kBlocks; ++i) table.push_back(i);
    for (size_t i = table.size() - 1; i > 0; --i) std::swap(table[i], table[rnd() % (i + 1)]);
    d_table = pool.upload(table);
    d_slots = pool.upload(slots);
    norm = pool.upload(halves(512, 0.5f));
    std::vector<float> inv(32);
    for (int i = 0; i < 32; ++i) inv[i] = 1.0f / std::pow(8e6f, static_cast<float>(i) / 32.0f);
    inv_freq = pool.upload(inv);
    const auto whole = [&](size_t bytes) { return (bytes + granule - 1) / granule * granule; };
    // Three banks of places, which the groups share. The first one is the mirror too.
    uint8_t* shared[3];
    size_t each[3];
    for (int a = 0; a < 3; ++a) {
      each[a] = whole(std::max(kSets * 8, kRamBlocks * kBlock) * static_cast<size_t>(kBytes[a]));
      shared[a] = pool.mapped({part(0, each[a], false), part(each[a], each[a], false), part(2 * each[a], each[a], false)},
                              3 * each[a]);
    }
    for (int l = 0; l < kLayers; ++l) {
      Bank t{}, p{};
      const int sub = l < 3 ? l : l - 3;
      for (int a = 0; a < 3; ++a) {
        const size_t row = kBytes[a], ram = whole(static_cast<size_t>(kRamBlocks) * kBlock * row);
        uint8_t* const range = pool.mapped(
            {part(0, whole((static_cast<size_t>(kCardBlocks) * kBlock + kSeqs * kFineSlot) * row), false),
             part(kPlaces * row, each[a], false, shared[a] + sub * each[a]),
             part(kMirror * row, each[a], false, shared[a]), part(kRam * row, ram, true)},
            kRam * row + ram);
        uint8_t* const card = pool.gpu<uint8_t>((static_cast<size_t>(kSeqs) * kBlocks * kBlock + kSeqs * kFineSlot) * row);
        (a == 0 ? t.latent : a == 1 ? t.rotary : t.scales) = range;
        (a == 0 ? p.latent : a == 1 ? p.rotary : p.scales) = card;
      }
      tiered.push_back(t);
      plain.push_back(p);
    }
    tiers.card_rows = kCardBlocks * kBlock;
    tiers.ram_first = kRam;
    tiers.ram_rows = kRamBlocks * kBlock;
    tiers.cache_first = kPlaces;
    tiers.cache_sets = kSets;
    tiers.cache_places = pool.gpu<uint64_t>(kSets * 8);
    tiers.cache_missed = pool.gpu<int32_t>(kSets * 8 * 2);
    tiers.cache_state = pool.gpu<int32_t>(4);
  }

  // The descriptions of the four ways to read rows in RAM.
  OnecatMlaSparseTiers direct() const {
    OnecatMlaSparseTiers t = tiers;
    t.cache_places = nullptr;
    return t;
  }
  OnecatMlaSparseTiers mirror() const {
    OnecatMlaSparseTiers t = tiers;
    t.mirror_first = kMirror;
    return t;
  }
  OnecatMlaSparseTiers cache(int group) const {
    OnecatMlaSparseTiers t = tiers;
    t.cache_group = group;
    return t;
  }
  // How many rows of blocks have a place in the cache, in any group.
  int places_of(const std::vector<int32_t>& blocks) {
    std::vector<uint32_t> tags;
    for (const uint64_t place : download(static_cast<const uint64_t*>(tiers.cache_places), kSets * 8)) tags.push_back(static_cast<uint32_t>(place));
    std::sort(tags.begin(), tags.end());
    int found = 0;
    for (const int32_t block : blocks) {
      for (int i = (block - kCardBlocks) * kBlock; block >= kCardBlocks && i < (block - kCardBlocks + 1) * kBlock; ++i) {
        for (int g = 0; g < kGroups; ++g) {
          found += std::binary_search(tags.begin(), tags.end(), static_cast<uint32_t>(1 + i + g * tiers.ram_rows));
        }
      }
    }
    return found;
  }

  // Copies blocks in all banks at once.
  void copy(const std::vector<int32_t>& src, const std::vector<int32_t>& dst) {
    const int before = places_of(dst), others = places_of(src);
    const OnecatMlaSparseTiers where = cache(0);
    for (const bool ram : {false, true}) {
      std::vector<OnecatKvBlockArray> arrays;
      for (const Bank& bank : ram ? tiered : plain) {
        for (int a = 0; a < 3; ++a) {
          OnecatKvBlockArray x{};
          x.base = bank.array(a);
          x.bytes_per_block = kBlock * kBytes[a];
          x.jump_from = ram ? kCardBlocks : INT32_MAX;
          x.jump_bytes = static_cast<int64_t>(kRam - tiers.card_rows) * kBytes[a];
          arrays.push_back(x);
        }
      }
      OnecatKvBlockCopyManyDesc d{};
      d.arrays = pool.upload(arrays);
      d.src_blocks = pool.upload(src);
      d.dst_blocks = pool.upload(dst);
      d.tiers = ram ? &where : nullptr;
      d.num_arrays = static_cast<int32_t>(arrays.size());
      d.num_pairs = static_cast<int32_t>(src.size());
      d.block_size = kBlock;
      d.num_groups = kGroups;
      ok(onecat_kv_block_copy_many(&d, stream) == ONECAT_OK, "copy blocks");
    }
    ok(before > 0 && places_of(dst) == 0 && places_of(src) == others, "the targets lose their places, others keep theirs");
    std::printf("  %zu blocks copied, %d places dropped\n", src.size(), before);
    keep();
  }
  void forget() { ok(onecat_memset_async(tiers.cache_places, 0, kSets * 64, stream) == ONECAT_OK, "forget"); }

  // New values at `positions` for one layer, in both banks.
  void write(int layer, const std::vector<int32_t>& seqs, const std::vector<int32_t>& positions,
             const OnecatMlaSparseTiers& where, bool opens) {
    const int n = static_cast<int>(positions.size());
    float* const turns = pool.gpu<float>(static_cast<size_t>(n) * 64);
    const int32_t *d_pos = pool.upload(positions), *d_seq = pool.upload(seqs);
    OnecatRopeAnglesDesc a{};
    a.positions = d_pos;
    a.inv_freq_fp32 = inv_freq;
    a.out_cos_sin_fp32 = turns;
    a.num_tokens = n;
    a.num_axes = 1;
    a.num_pairs = 32;
    ok(onecat_rope_angles_fp32(&a, stream) == ONECAT_OK, "angles");
    OnecatMlaSparseRowWriteDesc d{};
    d.kv_raw_fp16 = pool.upload(halves(static_cast<size_t>(n) * kRow, 3.0f));
    d.latent_norm_fp16 = norm;
    d.rope_cos_sin_fp32 = turns;
    d.block_table = d_table;
    d.state_slots = d_slots;
    d.token_to_seq = d_seq;
    d.positions = d_pos;
    d.num_tokens = n;
    d.max_blocks_per_seq = kBlocks;
    d.block_size = kBlock;
    d.slot_rows = kFine;
    d.slot_ring = kFineRing;
    d.norm_eps = 1e-5f;
    d.slot_base = kSeqs * kBlocks * kBlock;
    plain[layer].fill(d);
    ok(onecat_attn_mla_sparse_row_write_int4(&d, stream) == ONECAT_OK, "write on the card");
    d.slot_base = tiers.card_rows;
    d.tiers = &where;
    d.opens_group = opens ? 1 : 0;
    tiered[layer].fill(d);
    ok(onecat_attn_mla_sparse_row_write_int4(&d, stream) == ONECAT_OK, "write with rows in RAM");
  }

  Rows gather(const Bank& bank, const std::vector<int32_t>& rows) {
    Rows out;
    const int32_t* const d_rows = pool.upload(rows);
    const int n = static_cast<int>(rows.size());
    for (int a = 0; a < 3; ++a) {
      uint8_t* const to = pool.gpu<uint8_t>(static_cast<size_t>(n) * kBytes[a]);
      gather_kernel<<<(static_cast<size_t>(n) * kBytes[a] / 8 + 255) / 256, 256>>>(bank.array(a), d_rows, to, kBytes[a], n);
      out.of[a] = download(to, static_cast<size_t>(n) * kBytes[a]);
    }
    return out;
  }

  // What a step of tokens at `positions` reads from the banks of a group. With a cache, the first bank has the rows of
  // the step by now, and the others get theirs behind the lists, right before they are read.
  void read(const std::vector<int>& layers, const std::vector<int32_t>& seqs, const std::vector<int32_t>& positions, int near,
            const OnecatMlaSparseTiers& where, const char* what) {
    const int n = static_cast<int>(positions.size()), stride = kTopK + kFine + kFineLast;
    std::vector<int32_t> picks(static_cast<size_t>(n) * kTopK);
    for (int t = 0; t < n; ++t) {
      // Rows of the recent past, or from everywhere.
      std::vector<int32_t> order(positions[t] + 1);
      for (size_t i = 0; i < order.size(); ++i) order[i] = static_cast<int32_t>(i);
      const size_t from = near > 0 && order.size() > static_cast<size_t>(near) ? order.size() - near : 0;
      for (size_t i = order.size() - 1; i > from; --i) std::swap(order[i], order[from + rnd() % (i - from + 1)]);
      for (int j = 0; j < kTopK; ++j) picks[static_cast<size_t>(t) * kTopK + j] = j < static_cast<int>(order.size() - from) ? order[from + j] : -1;
    }
    OnecatMlaSparseRowListDesc ld{};
    ld.topk_tokens = pool.upload(picks);
    ld.block_table = d_table;
    ld.state_slots = d_slots;
    ld.token_to_seq = pool.upload(seqs);
    ld.positions = pool.upload(positions);
    ld.num_tokens = n;
    ld.top_k = kTopK;
    ld.list_stride = stride;
    ld.max_blocks_per_seq = kBlocks;
    ld.block_size = kBlock;
    ld.fine_rows = kFine;
    ld.fine_ring = kFineRing;
    ld.fine_last = kFineLast;
    std::vector<int32_t> lists[2], counts[2];
    int32_t *d_lists[2], *d_counts[2];
    for (const bool ram : {false, true}) {
      d_lists[ram] = ld.row_lists = pool.gpu<int32_t>(static_cast<size_t>(n) * stride);
      d_counts[ram] = ld.row_counts = pool.gpu<int32_t>(static_cast<size_t>(n) * 4);
      ld.fine_base = ram ? tiers.card_rows : kSeqs * kBlocks * kBlock;
      ld.tiers = ram ? &where : nullptr;
      ok(onecat_attn_mla_sparse_row_list(&ld, stream) == ONECAT_OK, "lists");
    }
    const bool cached = where.cache_places != nullptr && where.mirror_first == 0;
    int fetched = 0;
    if (cached) {
      const std::vector<int32_t> s = download(tiers.cache_state, 4);
      fetched = s[2 + (s[1] & 1)];
      std::vector<OnecatMlaSparseRowBank> banks;
      for (const int l : layers) {
        banks.push_back({});
        tiered[l].fill(banks.back());
      }
      OnecatMlaSparseRowFetchDesc fd{};
      fd.banks = banks.data();
      fd.num_banks = static_cast<int32_t>(banks.size());
      fd.tiers = &where;
      ok(onecat_attn_mla_sparse_row_fetch_int4(&fd, stream) == ONECAT_OK, "fetch");
      const std::vector<int32_t> after = download(tiers.cache_state, 4);
      ok(after[0] == s[1] + 1 && after[2 + (after[0] & 1)] == 0 && fetched <= kSets * 8, "the next step is open");
    }
    for (const int i : {0, 1}) {
      lists[i] = download(d_lists[i], static_cast<size_t>(n) * stride);
      counts[i] = download(d_counts[i], static_cast<size_t>(n) * 4);
    }
    ok(counts[0] == counts[1], "counts");
    std::vector<int32_t> rows[2];
    int in_ram = 0, copied = 0;
    for (int t = 0; t < n; ++t) {
      for (int i = 0; i < counts[0][static_cast<size_t>(t) * 4 + 2]; ++i) {
        const int32_t a = lists[0][static_cast<size_t>(t) * stride + i], b = lists[1][static_cast<size_t>(t) * stride + i];
        rows[0].push_back(a);
        rows[1].push_back(b);
        in_ram += b >= kRam;
        copied += b >= kPlaces && b < kRam;
        if (cached) ok(b < kPlaces + kSets * 8 || b >= kRam, "a place of the cache");
      }
    }
    for (const int l : layers) {
      if (cached && l != layers[0]) write(l, seqs, positions, where, false);
      ok(gather(plain[l], rows[0]) == gather(tiered[l], rows[1]), what);
    }
    // The same bits from the attention, in one block per token and in several.
    const int l = layers.back();
    const uint16_t* const q = pool.upload(halves(static_cast<size_t>(n) * kHeads * kRow, 0.7f));
    for (const bool splits : {false, true}) {
      size_t bytes = 0;
      ok(onecat_attn_mla_sparse_int4_workspace_bytes(n, kHeads, stride, &bytes) == ONECAT_OK, "workspace");
      std::vector<uint16_t> out[2];
      for (const bool ram : {false, true}) {
        OnecatMlaSparseInt4Desc d{};
        (ram ? tiered : plain)[l].fill(d);
        d.q_fp16 = q;
        d.row_lists = d_lists[ram];
        d.row_counts = d_counts[ram];
        uint16_t* const to = pool.gpu<uint16_t>(static_cast<size_t>(n) * kHeads * 512);
        d.out_fp16 = to;
        d.workspace = splits ? pool.gpu<uint8_t>(bytes + 16) : nullptr;
        d.workspace_bytes = splits ? bytes : 0;
        d.num_tokens = n;
        d.num_heads = kHeads;
        d.list_stride = stride;
        d.softmax_scale = 0.0625f;
        d.typical_scale = 0.2f;
        ok(onecat_attn_mla_sparse_int4(&d, stream) == ONECAT_OK, "attention");
        out[ram] = download(to, static_cast<size_t>(n) * kHeads * 512);
      }
      ok(out[0] == out[1], "attention over rows in RAM");
    }
    std::printf("  %-28s %3d tokens, %6zu rows: %6d copies, %6d straight from RAM, %5d fetched\n", what, n, rows[0].size(), copied,
                in_ram, fetched);
    // Give the memory of the step back.
    keep();
  }

  size_t kept = 0;
  void keep() {
    if (kept == 0) return;
    ok(cudaDeviceSynchronize() == cudaSuccess, "sync");
    while (pool.all.size() > kept) {
      onecat_vram_free(pool.sess, pool.all.back());
      pool.all.pop_back();
    }
  }
};

void rows_in_ram(OnecatSession sess, size_t granule) {
  Test t(sess, granule);
  t.kept = t.pool.all.size();
  const auto tokens = [](int n, int end, std::vector<int32_t>& seqs, std::vector<int32_t>& positions) {
    seqs.clear();
    positions.clear();
    for (int i = 0; i < n; ++i) {
      seqs.push_back(i % kSeqs);
      positions.push_back(end - 1 - i / kSeqs);
    }
  };
  // The context of both sequences up to 5,500 tokens, in steps that a ring of fine rows can hold.
  std::vector<int32_t> seqs, positions;
  for (int end = kFineRing; end < 5500 + kFineRing; end += kFineRing) {
    const int last = std::min(end, 5500);
    tokens(kSeqs * (last - end + kFineRing), last, seqs, positions);
    for (int l = 0; l < kLayers; ++l) t.write(l, seqs, positions, t.direct(), false);
    t.keep();
  }
  const std::vector<std::vector<int>> groups{{0, 1, 2}, {3, 4}};
  tokens(5, 5500, seqs, positions);
  t.read(groups[0], seqs, positions, 0, t.direct(), "no copies");

  // Steps that write rows and read others.
  int end = 5500;
  const auto step = [&](int n, int near, bool rewrite) {
    end += rewrite ? 0 : n / kSeqs;
    tokens(n, end, seqs, positions);
    for (int g = 0; g < kGroups; ++g) {
      const OnecatMlaSparseTiers where = t.cache(g);
      t.write(groups[g][0], seqs, positions, where, true);
      t.read(groups[g], seqs, positions, near, where, g == 0 ? "cache, first group" : "cache, second group");
    }
  };
  for (int i = 0; i < 4; ++i) step(8, 300, false);
  step(8, 300, true);     // drafts that were wrong: the same positions again
  step(2, 0, false);      // everywhere: most places go to other rows
  step(16, 3000, false);  // more rows than places
  step(8, 300, false);

  // Old blocks take the place of the last ones, which the cache knows.
  std::vector<int32_t> src, dst;
  for (int i = 0; i < 12; ++i) {
    const int32_t* const own = t.table.data() + (i % kSeqs) * kBlocks;
    src.push_back(own[20 + i]);
    dst.push_back(own[end / kBlock - i / kSeqs]);
  }
  t.copy(src, dst);
  for (int i = 0; i < 2; ++i) step(8, 300, false);

  // A prompt chunk through the mirror, which overwrites the places.
  tokens(64, end += 32, seqs, positions);
  for (const int l : {0, 4}) {
    for (int a = 0; a < 3; ++a) {
      uint8_t* const at = t.tiered[l].array(a);
      const size_t row = kBytes[a];
      ok(cudaMemcpy(at + kMirror * row, at + kRam * row, static_cast<size_t>(kRamBlocks) * kBlock * row, cudaMemcpyDefault) ==
             cudaSuccess,
         "copy to the mirror");
    }
    t.write(l, seqs, positions, t.mirror(), true);
    t.read({l}, seqs, positions, 0, t.mirror(), "mirror");
  }
  for (const int l : {1, 2, 3}) t.write(l, seqs, positions, t.direct(), false);
  t.forget();
  for (int i = 0; i < 2; ++i) step(8, 300, false);
}

}  // namespace

int main() {
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
    std::printf("[SKIP] no GPU\n");
    return 0;
  }
  OnecatSession sess = nullptr;
  ok(onecat_session_create(0, &sess) == ONECAT_OK, "session");
  size_t granule = 0;
  ok(onecat_vram_mapped_granule(sess, &granule) == ONECAT_OK, "granule");
  if (granule == 0) {
    std::printf("[SKIP] the driver cannot map CPU RAM for this card\n");
  } else {
    ranges(sess, granule);
    rows_in_ram(sess, granule);
    std::printf("PASS\n");
  }
  onecat_session_destroy(sess);
  return 0;
}
