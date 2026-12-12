// lfm3_kernels_test - LFM3's prompt-pass kernels (d1-Omni-2B's text model) on the card against their host twins
// (tests/kernels/lfm3_ref.h):
//   1. the norm and the sandwich at hidden 2048, eps 1e-5: pf_res_fold (SP0, _Z) + kol_norm_finish + kol_post_add,
//      residual, x, a and every chunk sum bit-exact;
//   2. the short convolution (lfm3_short_conv) over 300 rows: bit-exact;
//   3. the attention prep (kol_attn_prep LFM3) over 37 rows, both RoPE tables (full: zero-tail partial at theta 1e6;
//      sliding: whole head at 1e4) at positions to 4130: q, k, v bit-exact; the gate within one bf16 ulp (OpenCL's
//      `exp` is not the host's), the count printed;
//   4. the flash attention over the pass's own rows against fp64 (cosine >= 0.99999 a row and head): the full layer's
//      `set` mask (state 600 rows, three questions; and a state alone) and the window of 256 over 1000 rows; the mask
//      by its effect: a question's rows bitwise unchanged when another question's K / V change, a state row changed;
//      replay bitwise;
//   5. the slot head: pf_gemm_T1 of 5 rows against a [vocab][2048] table (the tied embedding's layout), every logit
//      within cosine 0.99999 of fp64 per row.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "check.h"
#include "kernels/lfm3_kernels.h"
#include "kernels/lfm3_ref.h"
#include "kernels/prep_ref.h"
#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/memory.h"
#include "model/lfm3.h"
#include "runtime/control.h"
#include "runtime/prefill/context.h"
#include "runtime/prefill/gemm.h"
#include "runtime/prefill/gemm_l0.h"
#include "runtime/prefill/kernels.h"

namespace {

namespace kl = kernels::lfm3;
namespace lr = lfm3_ref;
using lr::f32;
using lr::rf;
using lr::rne;
using runtime::prefill::arg_val;
using runtime::prefill::KernelArg;
using runtime::prefill::PtrArg;

constexpr uint32_t H = kl::kHidden, HD = kl::kHd, QH = kl::kQHeads, KVH = kl::kKvHeads, QN = QH * HD, KVN = KVH * HD,
                   G = kl::kG, M = kl::kRows;
static_assert(H == lr::kHidden && QH == lr::kQHeads && KVH == lr::kKvHeads && kl::kQkvN == lr::kQkvN &&
                  kl::kQkvLd == lr::kQkvLd && G == lr::kG,
              "kernels::lfm3 and lfm3_ref disagree");

struct Rng {
  uint64_t s;
  explicit Rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull + 1) {}
  uint32_t u32() {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return uint32_t(s >> 16);
  }
  float uni(float lo, float hi) { return lo + (hi - lo) * float(u32() & 0xFFFFFF) / float(0x1000000); }
};
std::vector<uint16_t> rbf16(size_t n, float lo, float hi, uint64_t seed) {
  Rng r(seed);
  std::vector<uint16_t> v(n);
  for (uint16_t& e : v) e = rne(r.uni(lo, hi));
  return v;
}
std::vector<float> rf32(size_t n, float lo, float hi, uint64_t seed) {
  Rng r(seed);
  std::vector<float> v(n);
  for (float& e : v) e = r.uni(lo, hi);
  return v;
}
double cosine16(const std::vector<double>& a, const uint16_t* b) {
  double ab = 0, aa = 0, bb = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    const double x = f32(b[i]);
    ab += a[i] * x;
    aa += a[i] * a[i];
    bb += x * x;
  }
  return (aa == 0 && bb == 0) ? 1.0 : ab / std::sqrt(aa * bb);
}

struct Dev {
  l0::Context ctx{0};
  l0::CmdList imm = l0::CmdList::immediate(ctx);
  runtime::prefill::Context cx{ctx};
  runtime::prefill::KernelCache kc{ctx};
  template <class T>
  l0::Mem up(const std::vector<T>& v) {
    l0::Mem m(ctx, l0::MemKind::Device, std::max<size_t>(v.size() * sizeof(T), 4));
    imm.copy(m.ptr(), v.data(), v.size() * sizeof(T));
    return m;
  }
  l0::Mem zeros(size_t bytes) {
    l0::Mem m(ctx, l0::MemKind::Device, bytes);
    imm.fill(m.ptr(), 0u, bytes);
    return m;
  }
  template <class T>
  std::vector<T> rd(const l0::Mem& m, size_t n) {
    std::vector<T> v(n);
    imm.copy(v.data(), m.ptr(), n * sizeof(T));
    return v;
  }
  void go(const std::string& v, const char* entry, uint32_t gx, uint32_t gy, uint32_t gz,
          std::initializer_list<KernelArg> args) {
    cx.launch(kc(v, entry), gx, gy, gz, args);
    cx.wait();
  }
};

// ---- 1. the norm and the sandwich ----------------------------------------------------------------
void norms(Dev& dv) {
  const uint32_t C = 37;
  std::vector<uint16_t> resid = rbf16(size_t(C) * H, -2.f, 2.f, 10);
  for (uint32_t k = 0; k < H / 2; ++k) resid[k] = rne(f32(resid[k]) * 0.01f);   // unequal chunks
  const std::vector<float> part = rf32(size_t(C) * H, -0.5f, 0.5f, 11);
  std::vector<float> w(H), w2(H);
  for (uint32_t k = 0; k < H; ++k) {
    w[k] = rf(0.3f + float(k % 11) * 0.1f);
    w2[k] = rf(1.5f + float(k % 7) * 0.2f);
  }
  l0::Mem dr = dv.up(resid), dp = dv.up(part), dw = dv.up(w), dw2 = dv.up(w2), ss = dv.zeros(size_t(G) * M * 4),
          xn = dv.zeros(size_t(C) * H * 2), a = dv.zeros(size_t(C) * H * 2), sa = dv.zeros(size_t(G) * M * 4);
  dv.go(kl::fold_variant(false), "pf_res_fold", G, C, 1,
        {PtrArg(dp.ptr()), PtrArg(dr.ptr()), PtrArg(ss.ptr()), arg_val(M)});
  dv.go(kl::norm_variant(), "kol_norm_finish", kl::kNormW, C, 1,
        {PtrArg(ss.ptr()), PtrArg(dr.ptr()), PtrArg(dw.ptr()), PtrArg(xn.ptr())});
  std::vector<uint16_t> r_ref = resid, x_ref(size_t(C) * H);
  std::vector<float> s_ref(size_t(G) * M, 0.0f), s_c(size_t(G) * C);
  prep_ref::res_fold(nullptr, r_ref.data(), s_c.data(), C, H, 0, G);
  for (uint32_t g = 0; g < G; ++g)
    for (uint32_t m = 0; m < C; ++m) s_ref[size_t(g) * M + m] = s_c[size_t(g) * C + m];
  lr::norm_finish(s_ref.data(), r_ref.data(), w.data(), x_ref.data(), C, M);
  CHECK(dv.rd<uint16_t>(xn, size_t(C) * H) == x_ref);
  // the sandwich: the mixer's slice -> a, Σa²; kol_post_add -> resid, Σ resid²
  dv.go(kl::fold_variant(true), "pf_res_fold", G, C, 1,
        {PtrArg(dp.ptr()), PtrArg(a.ptr()), PtrArg(sa.ptr()), arg_val(M)});
  dv.go(kl::post_add_variant(), "kol_post_add", G, C, 1,
        {PtrArg(sa.ptr()), PtrArg(a.ptr()), PtrArg(dw2.ptr()), PtrArg(dr.ptr()), PtrArg(ss.ptr())});
  std::vector<uint16_t> a_ref(size_t(C) * H);
  for (size_t i = 0; i < a_ref.size(); ++i) a_ref[i] = rne(part[i]);
  std::vector<float> sa_ref(size_t(G) * M, 0.0f), so_ref(size_t(G) * M, 0.0f);
  {
    std::vector<uint16_t> t = a_ref;
    prep_ref::res_fold(nullptr, t.data(), s_c.data(), C, H, 0, G);
    for (uint32_t g = 0; g < G; ++g)
      for (uint32_t m = 0; m < C; ++m) sa_ref[size_t(g) * M + m] = s_c[size_t(g) * C + m];
  }
  lr::post_add(sa_ref.data(), a_ref.data(), w2.data(), r_ref.data(), so_ref.data(), C, M);
  CHECK(dv.rd<uint16_t>(a, size_t(C) * H) == a_ref);
  CHECK(dv.rd<uint16_t>(dr, size_t(C) * H) == r_ref);
  const std::vector<float> sod = dv.rd<float>(ss, size_t(G) * M);
  for (uint32_t g = 0; g < G; ++g)
    for (uint32_t m = 0; m < C; ++m) CHECK_EQ(sod[size_t(g) * M + m], so_ref[size_t(g) * M + m]);
  std::printf("1. norm + sandwich at hidden 2048, eps 1e-5, %u rows: x, a, resid and the chunk sums bit-exact\n", C);
}

// ---- 2. the short convolution --------------------------------------------------------------------
void conv(Dev& dv) {
  const uint32_t C = 300;
  const std::vector<float> part = rf32(size_t(C) * 3 * H, -2.f, 2.f, 20);
  std::vector<float> taps = rf32(size_t(H) * kl::kTaps, -0.6f, 0.6f, 21);
  for (float& t : taps) t = rf(t);
  l0::Mem dp = dv.up(part), dt = dv.up(taps), y = dv.zeros(size_t(C) * H * 2);
  dv.go(kl::conv_variant(), "lfm3_short_conv", H / kl::kConvWg, C, 1,
        {PtrArg(dp.ptr()), PtrArg(dt.ptr()), PtrArg(y.ptr()), arg_val(C)});
  std::vector<uint16_t> want(size_t(C) * H);
  lr::short_conv(part.data(), taps.data(), want.data(), C);
  CHECK(dv.rd<uint16_t>(y, size_t(C) * H) == want);
  std::printf("2. short convolution over %u rows x %u channels (7 taps, rows 0..5 with fewer): bit-exact\n", C, H);
}

// ---- 3. the attention prep -----------------------------------------------------------------------
void attn_prep(Dev& dv) {
  const uint32_t C = 37;
  const model::Lfm3Desc d;
  l0::Mem ctrl(dv.ctx, l0::MemKind::Shared, sizeof(runtime::Control));
  std::vector<float> qkn(2 * HD);
  for (uint32_t i = 0; i < 2 * HD; ++i) qkn[i] = rf(0.8f + float(i % 13) * 0.03f);
  l0::Mem dq = dv.up(qkn);
  uint32_t gate_off = 0;
  for (int sliding = 1; sliding >= 0; --sliding) {
    for (uint32_t pos : {0u, 4093u}) {   // the table at rows pos .. pos + C - 1
      const std::vector<float> rope = model::lfm3_rope_table(d, sliding, pos + C);
      l0::Mem drope = dv.up(rope);
      std::memset(ctrl.ptr(), 0, ctrl.size());
      ctrl.as<runtime::Control>()->pos = pos;
      ctrl.as<runtime::Control>()->n_active = C;
      const std::vector<float> part = rf32(size_t(C) * kl::kQkvLd, -1.f, 1.f, 30 + pos + sliding);
      l0::Mem dp = dv.up(part), aq = dv.zeros(size_t(C) * QN * 4), kc = dv.zeros(size_t(pos + C) * KVN * 2),
              vc = dv.zeros(size_t(pos + C) * KVN * 2), gt = dv.zeros(size_t(C) * QH * 4);
      dv.go(kl::attn_prep_variant(), "kol_attn_prep", QH + 2 * KVH, C, 1,
            {PtrArg(ctrl.ptr()), PtrArg(dp.ptr()), PtrArg(dq.ptr()), PtrArg(drope.ptr()), PtrArg(aq.ptr()),
             PtrArg(kc.ptr()), PtrArg(vc.ptr()), PtrArg(gt.ptr())});
      const std::vector<float> q = dv.rd<float>(aq, size_t(C) * QN), gate = dv.rd<float>(gt, size_t(C) * QH);
      const std::vector<uint16_t> k = dv.rd<uint16_t>(kc, size_t(pos + C) * KVN),
                                  v = dv.rd<uint16_t>(vc, size_t(pos + C) * KVN);
      for (uint32_t m = 0; m < C; ++m) {
        const lr::Prep want = lr::attn_prep(part.data(), m, qkn.data(), rope.data() + size_t(pos + m) * HD);
        CHECK(std::equal(want.q.begin(), want.q.end(), q.begin() + size_t(m) * QN));
        CHECK(std::equal(want.k.begin(), want.k.end(), k.begin() + size_t(pos + m) * KVN));
        CHECK(std::equal(want.v.begin(), want.v.end(), v.begin() + size_t(pos + m) * KVN));
        for (uint32_t h = 0; h < QH; ++h) {
          const float g = gate[size_t(m) * QH + h], w = want.gate[h];
          gate_off += g != w;
          CHECK(std::fabs(g - w) <= std::fabs(w) * 0x1p-7f);
        }
      }
    }
  }
  std::printf("3. attention prep, %u rows at positions 0 and 4093, full (zero-tail RoPE) and sliding tables: q, k, v "
              "bit-exact; gate %u of %u one bf16 ulp off the host's exp\n", C, gate_off, 4 * C * QH);
}

// ---- 4. the flash attention ----------------------------------------------------------------------
struct Layout {
  uint32_t C, S;
  std::vector<uint32_t> span;   // [C][2]
};
Layout layout(uint32_t C, uint32_t S, std::vector<uint32_t> ends) {
  Layout l{C, S, std::vector<uint32_t>(size_t(C) * 2, 0)};
  uint32_t first = S;
  for (uint32_t e : ends) {
    for (uint32_t r = first; r < e; ++r) {
      l.span[2 * r] = first;
      l.span[2 * r + 1] = e;
    }
    first = e;
  }
  for (uint32_t r = 0; r < S; ++r) l.span[2 * r + 1] = C;
  return l;
}

void flash(Dev& dv) {
  const uint32_t Cmax = 1000;
  std::vector<uint16_t> kf = rbf16(size_t(Cmax) * KVN, -1.f, 1.f, 50), vf = rbf16(size_t(Cmax) * KVN, -1.f, 1.f, 51);
  std::vector<float> q = rf32(size_t(Cmax) * QN, -1.f, 1.f, 52);
  for (float& v : q) v = rf(v);
  std::vector<float> gate = rf32(size_t(Cmax) * QH, 0.05f, 1.f, 53);
  for (float& v : gate) v = rf(v);
  l0::Mem dq = dv.up(q), dg = dv.up(gate), out = dv.zeros(size_t(Cmax) * QN * 2),
          out2 = dv.zeros(size_t(Cmax) * QN * 2);
  double worst = 1.0;
  struct Case {
    bool sliding;
    Layout lay;
  };
  const Case cases[] = {{false, layout(1000, 600, {700, 850, 1000})}, {false, layout(613, 613, {})},
                        {false, layout(77, 40, {41, 60, 77})},       {true, layout(1000, 0, {})},
                        {true, layout(200, 0, {})}};
  for (const Case& c : cases) {
    const uint32_t C = c.lay.C;
    l0::Mem dk = dv.up(kf), dvv = dv.up(vf), dspan = dv.up(c.lay.span);
    auto run = [&](l0::Mem& o, l0::Mem& K, l0::Mem& V) {
      dv.go(kl::flash_variant(c.sliding), "kol_pf_flash_attn", (C + kl::kRpw - 1) / kl::kRpw, KVH, QH / KVH / kl::kHpw,
            {PtrArg(dq.ptr()), PtrArg(K.ptr()), PtrArg(V.ptr()), PtrArg(o.ptr()), arg_val(0u), arg_val(C),
             arg_val(c.lay.S), PtrArg(dspan.ptr()), PtrArg(dg.ptr())});
    };
    run(out, dk, dvv);
    const std::vector<uint16_t> o = dv.rd<uint16_t>(out, size_t(C) * QN);
    double cw = 1.0;
    for (uint32_t t = 0; t < C; t += (t < 16 || t + 16 > C) ? 1 : 7)
      for (uint32_t h = 0; h < QH; h += 5) {
        const std::vector<double> want = lr::attention(q.data(), kf.data(), vf.data(), C, t, h, c.sliding,
                                                       kl::kWindow, c.lay.S, c.lay.span.data(), gate[t * QH + h]);
        cw = std::min(cw, cosine16(want, o.data() + (size_t(t) * QH + h) * HD));
      }
    worst = std::min(worst, cw);
    run(out2, dk, dvv);
    CHECK(dv.rd<uint16_t>(out2, size_t(C) * QN) == o);   // replay
    if (!c.sliding && c.lay.S < C) {
      // the mask by its effect: question 3's K / V changed - question 1's rows bitwise, row 0 (state) moves
      const uint32_t a = c.lay.span[2 * (C - 1)], b = C;
      std::vector<uint16_t> k2 = kf, v2 = vf;
      for (size_t i = size_t(a) * KVN; i < size_t(b) * KVN; ++i) {
        k2[i] = rne(-f32(k2[i]));
        v2[i] = rne(f32(v2[i]) * 0.5f);
      }
      l0::Mem dk2 = dv.up(k2), dv2 = dv.up(v2);
      run(out2, dk2, dv2);
      const std::vector<uint16_t> o2 = dv.rd<uint16_t>(out2, size_t(C) * QN);
      const uint32_t q1a = c.lay.S, q1b = c.lay.span[2 * c.lay.S + 1];
      CHECK(std::equal(o2.begin() + size_t(q1a) * QN, o2.begin() + size_t(q1b) * QN, o.begin() + size_t(q1a) * QN));
      CHECK(!std::equal(o2.begin(), o2.begin() + QN, o.begin()));
    }
    std::printf("   %s C %4u state %4u: worst cosine %.7f vs fp64\n", c.sliding ? "window 256" : "set", C, c.lay.S, cw);
  }
  CHECK(worst >= 0.99999);
  std::printf("4. flash attention at GQA 4 over the pass's rows: `set` (state + questions, state alone) and the window "
              "of 256: worst %.7f vs fp64 (bar 0.99999); another question's keys leave a question's rows bitwise; "
              "replay bitwise\n", worst);
}

// ---- 5. the slot head ----------------------------------------------------------------------------
void head(Dev& dv) {
  const uint32_t V = 4096, R = 5;   // a [V][2048] table as the tied embedding lies; 5 slot rows
  const std::vector<uint16_t> e = rbf16(size_t(V) * H, -0.05f, 0.05f, 60), x = rbf16(size_t(256) * H, -2.f, 2.f, 61);
  l0::Mem de = dv.up(e), dx = dv.up(x), lg = dv.zeros(size_t(256) * V * 4);
  const runtime::prefill::GemmBatch gb{R, H, V, 1, H, H, V, 0, 0, 0};
  runtime::prefill::gemm_l0(dv.cx, dv.kc, gb, dx.as<uint16_t>(), de.as<uint16_t>(), lg.as<float>(), true);
  dv.cx.wait();
  const std::vector<float> got = dv.rd<float>(lg, size_t(R) * V);
  double worst = 1.0;
  for (uint32_t r = 0; r < R; ++r) {
    double ab = 0, aa = 0, bb = 0;
    for (uint32_t v = 0; v < V; ++v) {
      double want = 0;
      for (uint32_t k = 0; k < H; ++k) want += double(f32(x[size_t(r) * H + k])) * f32(e[size_t(v) * H + k]);
      const double g = got[size_t(r) * V + v];
      ab += want * g;
      aa += want * want;
      bb += g * g;
    }
    worst = std::min(worst, ab / std::sqrt(aa * bb));
  }
  CHECK(worst >= 0.99999);
  std::printf("5. slot head: pf_gemm_T1 of %u rows against a [%u][2048] table, worst row cosine %.8f vs fp64\n", R, V,
              worst);
}

}  // namespace

int main() {
  Dev dv;
  std::printf("lfm3_kernels_test on %s\n", dv.ctx.name().c_str());
  norms(dv);
  conv(dv);
  attn_prep(dv);
  flash(dv);
  head(dv);
  std::printf("lfm3_kernels_test OK\n");
  return 0;
}
