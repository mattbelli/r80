// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — The sparse MLA over 4-bit rows and the operators around it, each against the same sums in double
// precision on the host. An operator's reference starts from what the operator before it left on the GPU.

#include "onecat/ops_attention_mla.h"
#include "onecat/runtime.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

constexpr int kLatent = 512, kRotary = 64, kRow = kLatent + kRotary, kBlock = 16, kSeqs = 2;
constexpr int kRing = 144, kKept = 128;  // rows per slot in a ring, in a copy of a ring
constexpr int kFine = 64, kFineRing = 160, kFineLast = 128, kFineSlot = kFine + kFineRing;  // fine rows of the pages
constexpr int kRingEntries = 256;
constexpr bool kQueryInt8 = false;  // the attention takes its queries as they are

void ok(bool good, const char* what) {
  if (good) return;
  std::fprintf(stderr, "FAIL %s (%s)\n", what, onecat_last_error());
  std::exit(1);
}

struct Pool {
  std::vector<void*> all;
  ~Pool() {
    for (void* p : all) cudaFree(p);
  }
  template <class T>
  T* gpu(size_t n) {
    void* p = nullptr;
    ok(cudaMalloc(&p, n * sizeof(T)) == cudaSuccess, "cudaMalloc");
    all.push_back(p);
    return static_cast<T*>(p);
  }
  template <class T>
  T* upload(const std::vector<T>& src) {
    T* const dst = gpu<T>(src.size());
    // The copy may return before the data is there, and streams of the library do not wait for it.
    ok(cudaMemcpy(dst, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice) == cudaSuccess &&
           cudaDeviceSynchronize() == cudaSuccess,
       "upload");
    return dst;
  }
};

template <class T>
std::vector<T> download(const T* src, size_t n) {
  std::vector<T> v(n);
  ok(cudaDeviceSynchronize() == cudaSuccess && cudaMemcpy(v.data(), src, n * sizeof(T), cudaMemcpyDeviceToHost) == cudaSuccess,
     "download");
  return v;
}

double value(uint16_t bits) {
  __half h;
  std::memcpy(&h, &bits, 2);
  return __half2float(h);
}

uint64_t state = 88172645463325252ull;
uint64_t rnd() {
  state ^= state << 13;
  state ^= state >> 7;
  state ^= state << 17;
  return state;
}

float normal() {
  float s = -6.0f;
  for (int i = 0; i < 12; ++i) s += static_cast<float>(rnd() % 100000) * 1e-5f;
  return s;
}

std::vector<uint16_t> halves(size_t n, float size) {
  std::vector<uint16_t> v(n);
  for (uint16_t& x : v) {
    const __half h = __float2half(normal() * size);
    std::memcpy(&x, &h, 2);
  }
  return v;
}

std::vector<float> floats(size_t n, float mean, float size) {
  std::vector<float> v(n);
  for (float& x : v) x = mean + normal() * size;
  return v;
}

struct Error {
  double diff = 0.0, size = 0.0;
  void add(double got, double want) {
    diff += (got - want) * (got - want);
    size += want * want;
  }
  void check(double limit, const char* what) const {
    const double e = size > 0.0 ? std::sqrt(diff / size) : std::sqrt(diff);
    std::printf("  %-34s error %.1e\n", what, e);
    ok(e < limit, what);
  }
};

struct Turn {
  double c, s;
};

void rotate(std::vector<double>& v, size_t at, const Turn* t) {
  for (int i = 0; i < 32; ++i) {
    const double x = v[at + 2 * i], y = v[at + 2 * i + 1];
    v[at + 2 * i] = x * t[i].c - y * t[i].s;
    v[at + 2 * i + 1] = y * t[i].c + x * t[i].s;
  }
}

// Orthonormal transform of the latent values, in double precision.
void hadamard(double* v) {
  for (int d = 1; d < kLatent; d <<= 1) {
    for (int i = 0; i < kLatent; ++i) {
      if ((i & d) != 0) continue;
      const double x = v[i], y = v[i + d];
      v[i] = x + y;
      v[i + d] = x - y;
    }
  }
  for (int i = 0; i < kLatent; ++i) v[i] /= std::sqrt(static_cast<double>(kLatent));
}

// All rows of a layer: the pages of both sequences, fine rows, rings, copies of rings.
struct Bank {
  int fine, ring, kept, rows;
  uint8_t *latent, *rotary;
  float* scales;
  std::vector<uint8_t> h_latent, h_rotary;
  std::vector<float> h_scales;

  Bank(Pool& pool, int paged)
      : fine(paged), ring(fine + kSeqs * kFineSlot), kept(ring + 2 * kSeqs * kRing), rows(kept + 2 * kSeqs * kKept),
        latent(pool.gpu<uint8_t>(static_cast<size_t>(rows) * 256)), rotary(pool.gpu<uint8_t>(static_cast<size_t>(rows) * 64)),
        scales(pool.gpu<float>(static_cast<size_t>(rows) * 2)) {}

  void read_back() {
    h_latent = download(latent, static_cast<size_t>(rows) * 256);
    h_rotary = download(rotary, static_cast<size_t>(rows) * 64);
    h_scales = download(scales, static_cast<size_t>(rows) * 2);
  }
  double latent_value(int row, int i) const {
    const int byte = h_latent[static_cast<size_t>(row) * 256 + i / 8 * 4 + i % 4];
    return ((i % 8 < 4 ? byte & 15 : byte >> 4) - 7.5) * h_scales[2 * static_cast<size_t>(row)];
  }
  double rotary_value(int row, int i) const {
    const size_t at = static_cast<size_t>(row);
    return (h_rotary[at * 64 + i] - 128.0) * h_scales[2 * at] * h_scales[2 * at + 1];
  }
  template <class Desc>
  void fill(Desc& d) const {
    d.latent_u4 = latent;
    d.rotary_u8 = rotary;
    d.scales_fp32 = scales;
  }
};

// Text behind pictures, whose slots shift the positions, and tokens with a position on each of three axes.
void check_positions_of_pictures(Pool& pool, OnecatStream stream) {
  constexpr int kTokens = 37, kPairs = 32;
  const std::vector<int32_t> slots{2, 0, 5}, shifts{-7, 99, -1000, 99, 99, 0};
  std::vector<int32_t> at(kTokens), seq(kTokens), at3(3 * kTokens), axis(kPairs);
  std::vector<float> inv(kPairs);
  for (int i = 0; i < kPairs; ++i) {
    inv[i] = 1.0f / std::pow(8e6f, static_cast<float>(i) / kPairs);
    axis[i] = i % 5 % 3;
  }
  for (int t = 0; t < kTokens; ++t) {
    at[t] = 2000 + 13 * t;
    seq[t] = t % 4 - 1;  // -1: a row that belongs to nobody
    for (int a = 0; a < 3; ++a) at3[3 * t + a] = 100 * t + a * a * 17;
  }
  for (const bool axes : {false, true}) {
    float* cs = pool.gpu<float>(kTokens * kPairs * 2);
    OnecatRopeAnglesDesc d{};
    d.positions = pool.upload(axes ? at3 : at);
    d.inv_freq_fp32 = pool.upload(inv);
    d.out_cos_sin_fp32 = cs;
    d.num_tokens = kTokens;
    d.num_axes = axes ? 3 : 1;
    d.num_pairs = kPairs;
    if (axes) {
      d.pair_axis = pool.upload(axis);
    } else {
      d.shift_by_slot = pool.upload(shifts);
      ok(onecat_rope_angles_fp32(&d, stream) == ONECAT_ERR_INVALID_ARG, "a shift needs slots");
      d.token_to_seq = pool.upload(seq);
      d.state_slots = pool.upload(slots);
    }
    ok(onecat_rope_angles_fp32(&d, stream) == ONECAT_OK, "angles of pictures");
    const std::vector<float> got = download(cs, kTokens * kPairs * 2);
    Error e;
    for (int t = 0; t < kTokens; ++t) {
      for (int i = 0; i < kPairs; ++i) {
        const int position = axes ? at3[3 * t + axis[i]] : at[t] + (seq[t] < 0 ? 0 : shifts[slots[seq[t]]]);
        const double a = static_cast<float>(position) * inv[i];
        e.add(got[2 * (t * kPairs + i)], std::cos(a));
        e.add(got[2 * (t * kPairs + i) + 1], std::sin(a));
      }
    }
    e.check(1e-6, axes ? "angles on three axes" : "angles with a shift");
  }
}

struct Case {
  int tokens, heads, context, top_k;
  bool ring;
  bool recent;  // the last rows before a token are in 8 bits
  float softmax_scale;
};

void run(const Case& c, OnecatStream stream) {
  const int heads = std::min(c.heads, onecat_attn_mla_sparse_int4_max_heads());
  std::printf("%d tokens, %d heads, context %d, top %d, softmax scale %.3f%s%s\n", c.tokens, heads, c.context, c.top_k,
              c.softmax_scale, c.ring ? ", rings" : "", c.recent ? ", last rows in 8 bits" : "");
  Pool pool;
  const int all = c.context * kSeqs, blocks = c.context / kBlock + 1, fine_ring = c.recent ? kFineRing : 0;
  const auto fine_row = [&](const Bank& bank, int slot, int at) {
    return bank.fine + slot * (kFine + fine_ring) + (at < kFine ? at : kFine + at % kFineRing);
  };

  // Positions of the whole context of both sequences, then the queries: the last tokens of each.
  std::vector<int32_t> pos(all), seq(all), table(kSeqs * blocks), slots{1, 0}, q_pos(c.tokens), q_seq(c.tokens);
  for (int i = 0; i < all; ++i) {
    pos[i] = i / kSeqs;
    seq[i] = i % kSeqs;
  }
  for (int i = 0; i < kSeqs * blocks; ++i) table[i] = kSeqs * blocks - 1 - i;
  for (int t = 0; t < c.tokens; ++t) {
    q_seq[t] = t % kSeqs;
    q_pos[t] = c.context - 1 - (t / kSeqs) % 8;
  }
  std::vector<float> inv(32);
  for (int i = 0; i < 32; ++i) inv[i] = 1.0f / std::pow(8e6f, static_cast<float>(i) / 32.0f);
  const float* d_inv = pool.upload(inv);
  const auto turns = [&](const std::vector<int32_t>& at, const float*& out) {
    float* cs = pool.gpu<float>(at.size() * 64);
    OnecatRopeAnglesDesc d{};
    d.positions = pool.upload(at);
    d.inv_freq_fp32 = d_inv;
    d.out_cos_sin_fp32 = cs;
    d.num_tokens = static_cast<int32_t>(at.size());
    d.num_axes = 1;
    d.num_pairs = 32;
    ok(onecat_rope_angles_fp32(&d, stream) == ONECAT_OK, "angles");
    const std::vector<float> got = download(cs, at.size() * 64);
    std::vector<Turn> want(at.size() * 32);
    Error e;
    for (size_t i = 0; i < want.size(); ++i) {
      const double a = static_cast<float>(at[i / 32]) * inv[i % 32];
      want[i] = {std::cos(a), std::sin(a)};
      e.add(got[2 * i], want[i].c);
      e.add(got[2 * i + 1], want[i].s);
    }
    e.check(1e-6, "angles");
    out = cs;
    return want;
  };
  const float *cs_all = nullptr, *cs_q = nullptr;
  const std::vector<Turn> t_all = turns(pos, cs_all), t_q = turns(q_pos, cs_q);
  check_positions_of_pictures(pool, stream);

  // Context rows: the pages with fine rows for the first positions, then the rings with other values.
  const int32_t *d_pos = pool.upload(pos), *d_seq = pool.upload(seq), *d_table = pool.upload(table), *d_slots = pool.upload(slots);
  const std::vector<uint16_t> norm = halves(kLatent, 0.5f);
  double norm_size = 0.0;
  for (const uint16_t w : norm) norm_size += value(w) * value(w) / kLatent;
  Bank bank(pool, kSeqs * blocks * kBlock);
  OnecatMlaSparseRowWriteDesc wd{};
  bank.fill(wd);
  wd.latent_norm_fp16 = pool.upload(norm);
  wd.state_slots = d_slots;
  wd.max_blocks_per_seq = blocks;
  wd.block_size = kBlock;
  wd.norm_eps = 1e-5f;
  for (const bool ring : {false, true}) {
    const std::vector<uint16_t> raw = halves(static_cast<size_t>(all) * kRow, 3.0f);
    wd.block_table = ring ? nullptr : d_table;
    wd.slot_base = ring ? bank.ring : bank.fine;
    wd.slot_rows = ring ? kRing : kFine;
    wd.slot_ring = ring ? 0 : fine_ring;
    // The ring overwrites itself, so its tokens go in chunks that fit.
    const uint16_t* d_raw = pool.upload(raw);
    for (int from = 0; from < all; from += kRing) {
      wd.kv_raw_fp16 = d_raw + static_cast<size_t>(from) * kRow;
      wd.rope_cos_sin_fp32 = cs_all + static_cast<size_t>(from) * 64;
      wd.token_to_seq = d_seq + from;
      wd.positions = d_pos + from;
      wd.num_tokens = std::min(kRing, all - from);
      ok(onecat_attn_mla_sparse_row_write_int4(&wd, stream) == ONECAT_OK, "row write");
    }
    bank.read_back();
    double worst_4 = 0.0, worst_8 = 0.0, worst_r = 0.0, worst_s = 0.0;
    for (int i = ring ? std::max(0, all - kSeqs * kRing) : 0; i < all; ++i) {
      const int slot = slots[seq[i]];
      const int main = ring ? bank.ring + 2 * (slot * kRing + pos[i] % kRing)
                            : table[seq[i] * blocks + pos[i] / kBlock] * kBlock + pos[i] % kBlock;
      // The fine half of a row that was written in 8 bits may be gone.
      const bool in_8 = ring || pos[i] < kFine || c.recent;
      const bool fine_left = ring || pos[i] < kFine || (c.recent && pos[i] >= c.context - kFineRing);
      const int fine = !fine_left ? -1 : ring ? main + 1 : fine_row(bank, slot, pos[i]);
      std::vector<double> v(kRow);
      double squares = 0.0, size = 0.0, peak = 0.0;
      for (int k = 0; k < kRow; ++k) v[k] = value(raw[static_cast<size_t>(i) * kRow + k]);
      for (int k = 0; k < kLatent; ++k) squares += v[k] * v[k];
      for (int k = 0; k < kLatent; ++k) v[k] *= value(norm[k]) / std::sqrt(squares / kLatent + 1e-5);
      hadamard(v.data());
      rotate(v, kLatent, &t_all[static_cast<size_t>(i) * 32]);
      for (int k = 0; k < kLatent; ++k) {
        size += v[k] * v[k] / kLatent;
        peak = std::max(peak, std::fabs(v[k]));
      }
      const double s = in_8 ? peak / 127.5 * (fine >= 0 ? 1.0 : 16.0) : 0.38 * std::sqrt(size);
      worst_s = std::max(worst_s, std::fabs(bank.h_scales[2 * static_cast<size_t>(fine >= 0 ? fine : main)] / s - 1.0));
      for (int k = 0; k < kLatent; ++k) {
        const double got = bank.latent_value(main, k) + (fine >= 0 ? bank.latent_value(fine, k) : 0.0);
        const double want = in_8 ? v[k] : std::max(-7.5 * s, std::min(7.5 * s, v[k]));
        double& worst = fine >= 0 ? worst_8 : worst_4;
        worst = std::max(worst, std::fabs(got - want) / s);
      }
      double top = 0.0;
      for (int k = kLatent; k < kRow; ++k) top = std::max(top, std::fabs(v[k]));
      for (int k = 0; k < kRotary; ++k) {
        const double got = bank.rotary_value(main, k) + (fine >= 0 ? bank.rotary_value(fine, k) : 0.0);
        worst_r = std::max(worst_r, std::fabs(got - v[kLatent + k]) / (top / 127.0));
      }
    }
    std::printf("  %-34s largest error %.3f steps in 4 bits, %.3f in 8, rotary %.3f\n", ring ? "rows in the rings" : "rows in the pages",
                worst_4, worst_8, worst_r);
    ok(worst_4 < 0.502 && worst_8 < 0.502 && worst_r < 0.502 && worst_s < 1e-5, "row write values");
  }

  // Queries: 192 values of a head to the 512 latent ones, 64 rotated.
  const auto linear = [&](const uint16_t* in, const std::vector<uint16_t>& in_host, int in_dim, int out_dim, int rotary) {
    std::vector<float> w = floats(static_cast<size_t>(heads) * in_dim * out_dim, 0.0f, 0.05f);
    uint8_t* packed = pool.gpu<uint8_t>(w.size() + static_cast<size_t>(heads) * out_dim * 4);
    OnecatHeadLinearPackDesc k{};
    k.src_fp32 = pool.upload(w);
    k.factor = 0.75f;
    k.weight_packed = packed;
    k.head_stride = static_cast<int64_t>(in_dim) * out_dim;
    k.out_stride = 1;
    k.in_stride = out_dim;
    k.num_heads = heads;
    k.in_dim = in_dim;
    k.out_dim = out_dim;
    ok(onecat_head_linear_pack_int8(&k, stream) == ONECAT_OK, "pack");
    // What the numbers are in 8 bits, with one scale per output.
    for (size_t i = 0; i < static_cast<size_t>(heads) * out_dim; ++i) {
      float* const first = &w[i / out_dim * in_dim * out_dim + i % out_dim];
      float peak = 0.0f;
      for (int a = 0; a < in_dim; ++a) peak = std::max(peak, std::fabs(first[a * out_dim]));
      for (int a = 0; a < in_dim; ++a) {
        first[a * out_dim] = std::nearbyint(first[a * out_dim] * (127.0f / peak)) * peak * (k.factor / 127.0f);
      }
    }
    const size_t in_row = in_dim + rotary, out_row = out_dim + rotary, n = static_cast<size_t>(c.tokens) * heads;
    uint16_t* out = pool.gpu<uint16_t>(n * out_row);
    OnecatHeadLinearDesc d{};
    d.input_fp16 = in;
    d.weight_packed = packed;
    d.rope_cos_sin_fp32 = cs_q;
    d.output_fp16 = out;
    d.num_tokens = c.tokens;
    d.num_heads = heads;
    d.in_dim = in_dim;
    d.out_dim = out_dim;
    d.rotary_dim = rotary;
    ok(onecat_head_linear_int8(&d, stream) == ONECAT_OK, "head linear");
    const std::vector<uint16_t> got = download(out, n * out_row);
    Error e;
    for (size_t i = 0; i < n; ++i) {
      std::vector<double> v(out_row, 0.0);
      const size_t head = i % heads;
      for (int a = 0; a < in_dim; ++a) {
        const double x = value(in_host[i * in_row + a]);
        for (int o = 0; o < out_dim; ++o) v[o] += x * w[(head * in_dim + a) * out_dim + o];
      }
      for (int a = 0; a < rotary; ++a) v[out_dim + a] = value(in_host[i * in_row + in_dim + a]);
      if (rotary != 0) rotate(v, out_dim, &t_q[i / heads * 32]);
      for (size_t o = 0; o < out_row; ++o) e.add(value(got[i * out_row + o]), v[o]);
    }
    e.check(4e-4, rotary != 0 ? "queries into the latent space" : "values out of the latent space");
    return std::pair<uint16_t*, std::vector<uint16_t>>(out, got);
  };
  const std::vector<uint16_t> q_raw = halves(static_cast<size_t>(c.tokens) * heads * 256, 0.7f);
  const auto [q, q_host] = linear(pool.upload(q_raw), q_raw, 192, kLatent, 64);

  // The rows of the picks and the last 128 ones of the rings.
  std::vector<int32_t> picks(static_cast<size_t>(c.tokens) * c.top_k);
  for (int t = 0; t < c.tokens; ++t) {
    std::vector<int32_t> order(q_pos[t] + 1);
    for (size_t i = 0; i < order.size(); ++i) order[i] = static_cast<int32_t>(i);
    for (size_t i = order.size() - 1; i > 0; --i) std::swap(order[i], order[rnd() % (i + 1)]);
    for (int j = 0; j < c.top_k; ++j) {
      picks[static_cast<size_t>(t) * c.top_k + j] = j < static_cast<int>(order.size()) ? order[j] : -1;
    }
    picks[static_cast<size_t>(t) * c.top_k + 3] = q_pos[t] + 1;  // after the token: not to be read
  }
  const int lead = c.ring ? kRingEntries : 0, last = c.recent ? kFineLast : 0;
  const int stride = lead + c.top_k + std::min(c.top_k, kFine + last);
  int32_t *d_lists = pool.gpu<int32_t>(static_cast<size_t>(c.tokens) * stride), *d_counts = pool.gpu<int32_t>(c.tokens * 4);
  OnecatMlaSparseRowListDesc ld{};
  ld.topk_tokens = pool.upload(picks);
  ld.block_table = d_table;
  ld.state_slots = d_slots;
  ld.token_to_seq = pool.upload(q_seq);
  ld.positions = pool.upload(q_pos);
  ld.row_lists = d_lists;
  ld.row_counts = d_counts;
  ld.num_tokens = c.tokens;
  ld.top_k = c.top_k;
  ld.list_stride = stride;
  ld.max_blocks_per_seq = blocks;
  ld.block_size = kBlock;
  ld.fine_base = bank.fine;
  ld.fine_rows = kFine;
  ld.fine_ring = fine_ring;
  ld.fine_last = last;
  ld.ring_base = bank.ring;
  ld.ring_len = c.ring ? kRing : 0;
  ok(onecat_attn_mla_sparse_row_list(&ld, stream) == ONECAT_OK, "row lists");
  const std::vector<int32_t> lists = download(d_lists, static_cast<size_t>(c.tokens) * stride), counts = download(d_counts, c.tokens * 4);
  for (int t = 0; t < c.tokens; ++t) {
    const int s = q_seq[t], in_ring = c.ring ? 2 * std::min(q_pos[t] + 1, kRingEntries / 2) : 0;
    std::vector<int32_t> want, others;
    for (int at = q_pos[t] + 1 - in_ring / 2; at <= q_pos[t] && c.ring; ++at) {
      const int row = bank.ring + 2 * (slots[s] * kRing + at % kRing);
      want.insert(want.end(), {row, row + 1});
    }
    for (int j = 0; j < c.top_k; ++j) {
      const int at = picks[static_cast<size_t>(t) * c.top_k + j];
      if (at < 0 || at > q_pos[t]) continue;
      const int row = table[s * blocks + at / kBlock] * kBlock + at % kBlock;
      if (at < kFine || at > q_pos[t] - last) want.insert(want.end(), {row, fine_row(bank, slots[s], at)});
      else others.push_back(row);
    }
    const int paired = static_cast<int>(want.size()) - in_ring;
    want.insert(want.end(), others.begin(), others.end());
    const int32_t *list = &lists[static_cast<size_t>(t) * stride], *count = &counts[static_cast<size_t>(t) * 4];
    ok(count[0] == in_ring && count[1] == paired && count[2] == static_cast<int>(want.size()) - in_ring, "row counts");
    ok(std::equal(want.begin(), want.end(), list + lead - in_ring), "row lists");
  }

  // Attention over them, in one block per token and in several, with the rings and without.
  size_t bytes = 0;
  ok(onecat_attn_mla_sparse_int4_workspace_bytes(c.tokens, heads, stride, &bytes) == ONECAT_OK, "workspace size");
  const size_t outs = static_cast<size_t>(c.tokens) * heads * kLatent;
  uint16_t* out = pool.gpu<uint16_t>(outs);
  OnecatMlaSparseInt4Desc d{};
  bank.fill(d);
  d.q_fp16 = q;
  d.row_lists = d_lists;
  d.row_counts = d_counts;
  d.out_fp16 = out;
  d.num_tokens = c.tokens;
  d.num_heads = heads;
  d.list_stride = stride;
  d.ring_entries = lead;
  d.softmax_scale = c.softmax_scale;
  d.typical_scale = static_cast<float>(0.38 * std::sqrt(norm_size));
  std::vector<uint16_t> got;
  const auto attend = [&](bool splits, bool ring, const char* what) {
    d.with_ring = ring ? 1 : 0;
    d.workspace = splits ? pool.gpu<uint8_t>(bytes + 16) : nullptr;
    d.workspace_bytes = splits ? bytes : 0;
    ok(onecat_attn_mla_sparse_int4(&d, stream) == ONECAT_OK, "attention");
    got = download(out, outs);
    ok(onecat_attn_mla_sparse_int4(&d, stream) == ONECAT_OK && download(out, outs) == got, "attention repeats bit by bit");
    Error e;
    for (int t = 0; t < c.tokens; t += std::max(1, c.tokens / 6)) {
      const int32_t* count = &counts[static_cast<size_t>(t) * 4];
      const int in_ring = ring ? count[0] : 0, paired = in_ring + count[1], total = in_ring + count[2];
      const int32_t* list = &lists[static_cast<size_t>(t) * stride] + lead - in_ring;
      for (int h = 0; h < heads; ++h) {
        const size_t head = static_cast<size_t>(t) * heads + h;
        std::vector<double> qv(kRow), score(total), sum(kLatent, 0.0);
        for (int k = 0; k < kRow; ++k) qv[k] = value(q_host[head * kRow + k]);
        for (const auto& [from, to] : {std::pair<int, int>(0, kLatent), std::pair<int, int>(kLatent, kRow)}) {
          double peak = 0.0;
          for (int k = from; k < to; ++k) peak = std::max(peak, std::fabs(qv[k]));
          const double unit = static_cast<double>(__half2float(__float2half_rn(static_cast<float>(127.0 / peak))));
          for (int k = from; k < to && kQueryInt8; ++k) qv[k] = std::nearbyint(qv[k] * unit) / unit;
        }
        double top = -1e300, weights = 0.0;
        for (int i = 0; i < total; ++i) {
          for (int k = 0; k < kLatent; ++k) score[i] += qv[k] * bank.latent_value(list[i], k);
          for (int k = 0; k < kRotary; ++k) score[i] += qv[kLatent + k] * bank.rotary_value(list[i], k);
          score[i] *= c.softmax_scale;
        }
        for (int i = 0; i < paired; i += 2) score[i] = score[i + 1] = score[i] + score[i + 1];
        for (const double x : score) top = std::max(top, x);
        for (int i = 0; i < total; ++i) {
          const double w = std::exp(score[i] - top);
          if (i >= paired || i % 2 == 0) weights += w;
          for (int k = 0; k < kLatent; ++k) sum[k] += w * bank.latent_value(list[i], k);
        }
        for (int k = 0; k < kLatent; ++k) e.add(value(got[head * kLatent + k]), sum[k] / weights);
      }
    }
    e.check(2e-3, what);
  };
  attend(false, c.ring, "attention, one block per token");
  attend(true, c.ring, "attention");
  if (c.ring) {
    attend(true, false, "attention without the rings");
    attend(true, true, "attention with them again");
  }
  linear(out, got, kLatent, 256, 0);

  // The rows of every slot to a place behind the rings and back into the other slot: attention must not notice.
  if (c.ring) {
    const auto copy = [&](const std::vector<int32_t>& runs) {
      OnecatMlaSparseRowCopyDesc r{};
      bank.fill(r);
      r.runs = pool.upload(runs);
      r.num_runs = static_cast<int32_t>(runs.size() / 3);
      r.max_rows = kFineSlot;
      ok(onecat_attn_mla_sparse_row_copy_int4(&r, stream) == ONECAT_OK, "row copy");
    };
    std::vector<int32_t> keep, back, fine, swapped{slots[1], slots[0]};
    for (int s = 0; s < kSeqs; ++s) {
      for (int at = std::max(0, c.context - kKept); at < c.context; ++at) {
        const int kept = bank.kept + 2 * (s * kKept + at % kKept);
        keep.insert(keep.end(), {bank.ring + 2 * (slots[s] * kRing + at % kRing), kept, 2});
        back.insert(back.end(), {kept, bank.ring + 2 * (swapped[s] * kRing + at % kRing), 2});
      }
    }
    copy(keep);
    copy(back);
    // Fine rows change places through the first kept rows, which are free again.
    const int slot = kFine + fine_ring;
    copy({bank.fine, bank.kept, slot});
    copy({bank.fine + slot, bank.fine, slot});
    copy({bank.kept, bank.fine + slot, slot});
    ld.state_slots = pool.upload(swapped);
    d.num_tokens = ld.num_tokens = std::min(c.tokens, kSeqs);  // the last token of each sequence: its ring was copied in full
    ok(onecat_attn_mla_sparse_row_list(&ld, stream) == ONECAT_OK, "row lists of copied rows");
    const size_t some = static_cast<size_t>(d.num_tokens) * heads * kLatent;
    ok(onecat_attn_mla_sparse_int4(&d, stream) == ONECAT_OK, "attention over copied rows");
    const std::vector<uint16_t> again = download(out, some);
    Error e;
    for (size_t i = 0; i < some; ++i) e.add(value(again[i]), value(got[i]));
    e.check(1e-3, "attention over copied rows");
  }

  // Inputs of the index search.
  constexpr int kIdx = 32;
  const int n = c.tokens;
  const std::vector<uint16_t> k_raw = halves(static_cast<size_t>(n) * 128, 2.0f), w_raw = halves(static_cast<size_t>(n) * kIdx, 1.0f);
  const std::vector<uint16_t> iq = halves(static_cast<size_t>(n) * kIdx * 128, 1.0f);
  const std::vector<float> ln_w = floats(128, 1.0f, 0.2f), ln_b = floats(128, 0.0f, 0.1f);
  const size_t idx_rows = static_cast<size_t>(kSeqs) * blocks * kBlock;
  int8_t* i_rows = pool.gpu<int8_t>(idx_rows * 128);
  float *i_scales = pool.gpu<float>(idx_rows * 2), *w_out = pool.gpu<float>(w_raw.size());
  int8_t* d_iq8 = pool.gpu<int8_t>(iq.size());
  OnecatRotaryIndexPrepDesc p{};
  p.k_raw_fp16 = pool.upload(k_raw);
  p.k_norm_weight_fp32 = pool.upload(ln_w);
  p.k_norm_bias_fp32 = pool.upload(ln_b);
  p.weights_raw_fp16 = pool.upload(w_raw);
  p.rope_cos_sin_fp32 = cs_q;
  p.q_raw_fp16 = pool.upload(iq);
  p.q_out_i8 = d_iq8;
  p.k_cache_i8 = i_rows;
  p.k_scales_fp32 = i_scales;
  p.q_weights_out_fp32 = w_out;
  p.block_table = d_table;
  p.token_to_seq = ld.token_to_seq;
  p.positions = ld.positions;
  p.num_tokens = std::min(n, 16);  // the queries above repeat their positions after 16
  p.idx_heads = kIdx;
  p.max_blocks_per_seq = blocks;
  p.block_size = kBlock;
  p.norm_eps = 1e-6f;
  p.weights_scale = 0.25f;
  ok(onecat_attn_rotary_index_prep_int8(&p, stream) == ONECAT_OK, "index inputs");
  const std::vector<int8_t> ik = download(i_rows, idx_rows * 128);
  const std::vector<float> is = download(i_scales, idx_rows * 2), iw = download(w_out, w_raw.size());
  const std::vector<int8_t> iq_got = download(d_iq8, iq.size());
  Error ew;
  double worst = 0.0, worst_q = 0.0;
  for (int t = 0; t < p.num_tokens; ++t) {
    std::vector<double> v(128);
    double mean = 0.0, var = 0.0;
    for (int i = 0; i < 128; ++i) mean += (v[i] = value(k_raw[static_cast<size_t>(t) * 128 + i])) / 128;
    for (int i = 0; i < 128; ++i) var += (v[i] - mean) * (v[i] - mean) / 128;
    for (int i = 0; i < 128; ++i) v[i] = (v[i] - mean) / std::sqrt(var + 1e-6) * ln_w[i] + ln_b[i];
    rotate(v, 0, &t_q[static_cast<size_t>(t) * 32]);
    const size_t row = static_cast<size_t>(table[q_seq[t] * blocks + q_pos[t] / kBlock]) * kBlock + q_pos[t] % kBlock;
    for (int i = 0; i < 128; ++i) {
      const double s = is[2 * row + i / 64];  // the same for both halves
      worst = std::max(worst, std::fabs(ik[row * 128 + i] * s - v[i]) / s);
    }
    for (int h = 0; h < kIdx; ++h) {
      const size_t at = static_cast<size_t>(t) * kIdx + h;
      double top = 0.0;
      for (int i = 0; i < 128; ++i) v[i] = value(iq[at * 128 + i]);
      rotate(v, 0, &t_q[static_cast<size_t>(t) * 32]);
      for (int i = 0; i < 128; ++i) top = std::max(top, std::fabs(v[i]));
      const double unit = top / 127.0;
      ew.add(iw[at], 0.25 * value(w_raw[at]) * unit);
      for (int i = 0; i < 128; ++i) worst_q = std::max(worst_q, std::fabs(iq_got[at * 128 + i] - v[i] / unit));
    }
  }
  std::printf("  %-34s largest error %.3f steps\n", "index keys", worst);
  ok(worst < 0.502, "index keys");
  std::printf("  %-34s largest error %.3f steps\n", "index queries", worst_q);
  ok(worst_q < 0.502, "index queries");
  ew.check(1e-6, "index head weights");
}

void gate(OnecatStream stream) {
  Pool pool;
  constexpr int kTokens = 5, kHidden = 6144;
  const std::vector<uint16_t> base = halves(kTokens * kHidden, 4.0f), h = halves(kTokens * kHidden, 5.0f);
  const std::vector<float> w = floats(kHidden, 0.0f, 0.01f);
  uint16_t* d_h = pool.upload(h);
  OnecatResidualGateDesc d{};
  d.base_fp16 = pool.upload(base);
  d.weight_fp32 = pool.upload(w);
  d.bias_fp32 = pool.upload(std::vector<float>{-0.7f});
  d.h_inout_fp16 = d_h;
  d.num_tokens = kTokens;
  d.hidden_size = kHidden;
  d.norm_eps = 1e-6f;
  ok(onecat_residual_gate_fp16(&d, stream) == ONECAT_OK, "residual gate");
  const std::vector<uint16_t> got = download(d_h, h.size());
  Error e;
  for (int t = 0; t < kTokens; ++t) {
    double squares = 0.0, dot = 0.0;
    const size_t at = static_cast<size_t>(t) * kHidden;
    for (int i = 0; i < kHidden; ++i) {
      squares += value(base[at + i]) * value(base[at + i]);
      dot += value(base[at + i]) * w[i];
    }
    const double beta = 1.0 / (1.0 + std::exp(0.7 - dot / std::sqrt(squares / kHidden + 1e-6)));
    for (int i = 0; i < kHidden; ++i) {
      e.add(value(got[at + i]), value(base[at + i]) + beta * (value(h[at + i]) - value(base[at + i])));
    }
  }
  e.check(4e-4, "residual gate");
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
  const OnecatStream stream = onecat_session_compute_stream(sess);
  for (const Case& c : {Case{1, 32, 700, 2048, false, false, 0.0625f}, Case{8, 22, 3000, 2048, true, true, 0.0625f},
                        Case{8, 21, 2500, 2048, false, true, 0.5f}, Case{37, 32, 2300, 2048, true, false, 0.0625f},
                        Case{37, 32, 2300, 2048, true, true, 0.0625f}, Case{150, 22, 600, 300, true, true, 0.25f},
                        Case{12, 24, 2600, 2048, true, true, 0.0625f}, Case{6, 22, 2100, 2048, true, true, 0.125f},
                        Case{3, 22, 60, 128, true, true, 0.0625f}, Case{5, 22, 150, 256, false, true, 0.0625f}}) {
    run(c, stream);
  }
  gate(stream);
  onecat_session_destroy(sess);
  std::printf("PASS\n");
  return 0;
}
