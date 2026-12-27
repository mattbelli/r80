// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.3.1 — A draft block over per-sequence context rings: every row that a sliding window can reach leads to the
// KV row of its position, before and after the ring has wrapped.

#include "onecat/ops_spec_decode.h"
#include "onecat/runtime.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

constexpr int kRows = 8, kBlock = 16, kRingBlocks = 130, kRing = kRingBlocks * kBlock;
constexpr int kTable = 2 * kRingBlocks + 1, kMask = 154856;

void ok(bool good, const char* what) {
  if (good) return;
  std::fprintf(stderr, "FAIL %s (%s)\n", what, onecat_last_error());
  std::exit(1);
}

int32_t* gpu(const std::vector<int32_t>& v) {
  int32_t* p = nullptr;
  ok(cudaMalloc(&p, v.size() * 4) == cudaSuccess, "cudaMalloc");
  // The copy may return before the data is there, and streams of the library do not wait for it.
  ok(cudaMemcpy(p, v.data(), v.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess &&
         cudaDeviceSynchronize() == cudaSuccess,
     "upload");
  return p;
}

std::vector<int32_t> host(const int32_t* p, size_t n) {
  std::vector<int32_t> v(n);
  ok(cudaMemcpy(v.data(), p, n * 4, cudaMemcpyDeviceToHost) == cudaSuccess, "download");
  return v;
}

}  // namespace

int main() {
  OnecatSession sess{};
  OnecatStream stream{};
  ok(onecat_session_create(0, &sess) == ONECAT_OK, "session");
  ok(onecat_stream_create(sess, 0, &stream) == ONECAT_OK, "stream");
  const std::vector<int32_t> anchors = {1, 7, 2071, 2072, 2073, 2079, 2080, 2081, 4159, 4160, 524287, 1, 90};
  const std::vector<int32_t> slots = {0, 3, 1, 2, 4, 5, 6, 7, 8, 9, 2060, 16, -1};
  const int n = static_cast<int>(slots.size());
  std::vector<int32_t> first(n);
  for (int s = 0; s < n; ++s) first[s] = 1000 + s;
  const std::vector<int32_t> none(static_cast<size_t>(n) * kTable, -7);

  OnecatSpecRingLayoutDesc d{};
  d.state_slots = gpu(slots), d.anchor_positions = gpu(anchors), d.anchor_words = gpu(first);
  d.out_words = gpu(none), d.out_positions = gpu(none), d.out_kv_rows = gpu(none);
  d.out_seq_lens = gpu(none), d.out_query_starts = gpu(none), d.out_block_table = gpu(none);
  d.num_seqs = n, d.rows = kRows, d.ring_blocks = kRingBlocks, d.block_size = kBlock;
  d.table_blocks = kTable, d.mask_word = kMask;
  ok(onecat_spec_ring_layout(&d, stream) == ONECAT_OK, "kernel");
  ok(onecat_stream_sync(stream) == ONECAT_OK, "sync");

  const auto words = host(d.out_words, n * kRows), at = host(d.out_positions, n * kRows);
  const auto kv = host(d.out_kv_rows, n * kRows), lens = host(d.out_seq_lens, n);
  const auto starts = host(d.out_query_starts, n + 1), table = host(d.out_block_table, none.size());
  for (int s = 0; s < n; ++s) {
    ok(starts[s] == s * kRows && starts[s + 1] == (s + 1) * kRows, "query starts");
    ok(lens[s] >= kRows && lens[s] <= kTable * kBlock, "length");
    for (int j = 0; j < kRows; ++j) {
      ok(words[s * kRows + j] == (j == 0 ? first[s] : kMask), "words");
      ok(at[s * kRows + j] == anchors[s] + j, "positions");
      const int64_t row = static_cast<int64_t>(slots[s]) * kRing + (anchors[s] + j) % kRing;
      ok(slots[s] < 0 ? kv[s * kRows + j] < 0 : kv[s * kRows + j] == row, "KV rows");
    }
    for (int back = 0; back < kRing; ++back) {
      const int position = anchors[s] + kRows - 1 - back, seen = lens[s] - 1 - back;
      ok((position < 0) == (seen < 0), "the first position is the first row");
      if (position < 0) break;
      const int64_t block = table[static_cast<size_t>(s) * kTable + seen / kBlock];
      const int64_t row = static_cast<int64_t>(slots[s]) * kRing + position % kRing;
      ok(slots[s] < 0 ? block < 0 : block * kBlock + seen % kBlock == row, "block table");
    }
  }

  // The draft block's own rows again, as context tokens this time. The last token is padding.
  std::vector<int32_t> seq(n * kRows + 1, -1);
  for (int t = 0; t < n * kRows; ++t) seq[t] = t / kRows;
  auto place = at;
  place.push_back(5);
  int32_t* const rows = gpu(std::vector<int32_t>(seq.size(), -7));
  ok(onecat_spec_ring_rows(gpu(seq), gpu(place), d.state_slots, rows, n * kRows + 1, kRing, stream) == ONECAT_OK,
     "rows kernel");
  ok(onecat_stream_sync(stream) == ONECAT_OK, "sync");
  const auto got = host(rows, seq.size());
  for (int t = 0; t < n * kRows; ++t) ok(got[t] == (slots[t / kRows] < 0 ? -1 : kv[t]), "rows of context tokens");
  ok(got.back() == -1, "row of a padded token");

  d.table_blocks = kTable - 1;
  ok(onecat_spec_ring_layout(&d, stream) == ONECAT_ERR_INVALID_ARG, "a table that is too short");
  std::printf("PASS\n");
  return 0;
}
