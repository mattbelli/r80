// SPDX-License-Identifier: Apache-2.0
// r80 — the certainty of DSpark's drafts against the formula in FP64, nothing written behind the last
// one, and the time of one launch in a queue of many.

#include "onecat/ops_spec_decode.h"
#include "onecat/runtime.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

constexpr int kH = 5120, kRank = 256, kWords = 300, kRows = 5, kMostSeqs = 16;

void ok(bool good, const char* what) {
  if (good) return;
  std::fprintf(stderr, "FAIL %s (%s)\n", what, onecat_last_error());
  std::exit(1);
}

uint64_t state = 88172645463325252ull;
float uniform() {
  state ^= state << 13;
  state ^= state >> 7;
  state ^= state << 17;
  return static_cast<float>(state >> 40) / 8388608.0f - 1.0f;
}

template <class T>
T* upload(const std::vector<T>& v) {
  T* d = nullptr;
  ok(cudaMalloc(&d, v.size() * sizeof(T)) == cudaSuccess, "cudaMalloc");
  ok(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice) == cudaSuccess &&
         cudaStreamSynchronize(nullptr) == cudaSuccess, "upload");
  return d;
}

struct Inputs {
  std::vector<float> hidden, pre, weight;
  std::vector<half> embed;
  std::vector<int32_t> tokens;
  float *d_hidden, *d_pre, *d_weight;
  half* d_embed;
  int32_t* d_tokens;
};

int32_t in_range(int32_t word) { return word < 0 || word >= kWords ? 0 : word; }

void check(OnecatStream stream, const Inputs& in, int seqs, int steps) {
  std::vector<int32_t> drafts(static_cast<size_t>(seqs) * steps);
  for (size_t i = 0; i < drafts.size(); ++i)
    drafts[i] = i % 7 == 3 ? kWords : i % 11 == 5 ? -1 : i % 5 == 0 ? kWords - 1 : static_cast<int32_t>(i * 37 % kWords);
  std::vector<float> out(drafts.size() + 4, 7.0f);
  int32_t* const d_drafts = upload(drafts);
  float* const d_out = upload(out);
  ok(onecat_spec_draft_certainty(in.d_hidden, in.d_pre, in.d_embed, in.d_weight, in.d_tokens, d_drafts, d_out, seqs,
                                 kRows, steps, kH, kRank, kWords, stream) == ONECAT_OK, "certainty");
  ok(onecat_stream_sync(stream) == ONECAT_OK, "sync");
  ok(cudaMemcpy(out.data(), d_out, out.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess, "download");
  double worst = 0.0, least = 1.0, most = 0.0;
  for (int s = 0; s < seqs; ++s)
    for (int i = 0; i < steps; ++i) {
      const size_t row = static_cast<size_t>(s) * kRows + i, at = static_cast<size_t>(s) * steps + i;
      const int32_t word = in_range(i == 0 ? in.tokens[row] : drafts[at - 1]);
      double score = 0.0;
      for (size_t c = 0; c < kH; ++c) {
        double x = 0.0;
        for (size_t k = 0; k < 4; ++k) x += double(in.pre[row * 4 + k]) * in.hidden[(row * 4 + k) * kH + c];
        score += x * in.weight[c];
      }
      for (size_t c = 0; c < kRank; ++c)
        score += double(__half2float(in.embed[static_cast<size_t>(word) * kRank + c])) * in.weight[kH + c];
      const double want = 1.0 / (1.0 + std::exp(-score));
      ok(std::fabs(want - out[at]) < 1e-5, "error");  // one by one: a maximum would pass over NaN
      worst = std::fmax(worst, std::fabs(want - out[at]));
      least = std::fmin(least, want);
      most = std::fmax(most, want);
    }
  for (size_t i = drafts.size(); i < out.size(); ++i) ok(out[i] == 7.0f, "written behind the last draft");
  std::printf("%2d sequences, %d drafts: certainty %.3f to %.3f, largest error %.1e\n", seqs, steps, least, most, worst);
  cudaFree(d_drafts);
  cudaFree(d_out);
}

}  // namespace

int main() {
  OnecatSession sess{};
  OnecatStream stream{};
  ok(onecat_session_create(0, &sess) == ONECAT_OK, "session");
  ok(onecat_stream_create(sess, 0, &stream) == ONECAT_OK, "stream");
  Inputs in;
  const size_t rows = kMostSeqs * kRows;
  in.hidden.resize(rows * 4 * kH);
  in.pre.resize(rows * 4);
  in.weight.resize(kH + kRank);
  in.embed.resize(static_cast<size_t>(kWords) * kRank);
  in.tokens.resize(rows);
  for (auto& v : in.hidden) v = 40.0f * uniform();
  for (auto& v : in.pre) v = 0.5f + 0.5f * uniform();
  for (auto& v : in.weight) v = 0.0015f * uniform();
  for (size_t c = kH; c < in.weight.size(); ++c) in.weight[c] *= 100.0f;
  for (auto& v : in.embed) v = __float2half(uniform());
  for (size_t i = 0; i < rows; ++i) in.tokens[i] = i % kRows ? 299 : static_cast<int32_t>(i * 13 % (kWords + 40)) - 20;
  in.d_hidden = upload(in.hidden);
  in.d_pre = upload(in.pre);
  in.d_weight = upload(in.weight);
  in.d_embed = upload(in.embed);
  in.d_tokens = upload(in.tokens);
  for (const int seqs : {1, 2, 4, kMostSeqs})
    for (const int steps : {1, 2, 4, 5}) check(stream, in, seqs, steps);

  int32_t* const d_drafts = upload(std::vector<int32_t>(rows, 1));
  float* const d_out = upload(std::vector<float>(rows, 0.0f));
  const auto run = [&](int seqs, int steps, int hidden) {
    return onecat_spec_draft_certainty(in.d_hidden, in.d_pre, in.d_embed, in.d_weight, in.d_tokens, d_drafts, d_out,
                                       seqs, kRows, steps, hidden, kRank, kWords, stream);
  };
  for (const int seqs : {1, 4}) {
    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < 2000; ++i) ok(run(seqs, kRows, kH) == ONECAT_OK, "queue");
    ok(onecat_stream_sync(stream) == ONECAT_OK, "sync");
    const std::chrono::duration<double, std::micro> took = std::chrono::steady_clock::now() - start;
    std::printf("%d sequences: %.2f us per launch\n", seqs, took.count() / 2000);
  }
  ok(run(0, kRows, kH) == ONECAT_OK, "no sequences");
  ok(run(1, kRows + 1, kH) != ONECAT_OK, "more drafts than rows");
  ok(run(1, 0, kH) != ONECAT_OK, "no drafts");
  ok(run(1, kRows, kH - 2) != ONECAT_OK, "width that is no multiple of 4");
  std::printf("PASS\n");
  return 0;
}
