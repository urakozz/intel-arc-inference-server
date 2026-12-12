#pragma once
#include <array>
#include <string>
#include <string_view>

#include "kernels/lfm3_variants.h"

// LFM3's prompt-pass binaries (d1-Omni-2B's text model), looked up by role in the generated table (the lfm3 rows of
// src/kernels/CMakeLists.txt). The shapes are d1-Omni-2B's: hidden 2048, 16 / 4 heads x 128, q||k||v||gate 3088
// (pitch 3328), window 256; a pass holds at most kRows rows (the kol_prep.cl builds' M: their Σ² stride).
namespace kernels::lfm3 {

inline constexpr unsigned kRows = 65536, kHidden = 2048, kQHeads = 16, kKvHeads = 4, kHd = 128;
inline constexpr unsigned kQkvN = 3088, kQkvLd = 3328, kWindow = 256, kTaps = 7;
inline constexpr unsigned kG = 16;                                    // pf_res_fold / norm / post-add chunks
inline constexpr unsigned kNormW = 16;                                // kol_norm_finish's work-groups a row
inline constexpr unsigned kPrepWg = 128, kConvWg = 256;
inline constexpr unsigned kKt = 64, kRpw = 8, kHpw = 4;               // the flash's key tile, rows, heads a work-group

inline std::string name(std::string_view role, std::array<unsigned, 4> key = {}) {
  return std::string(variant(kVariants, role, key));
}
inline std::string embed_variant() { return name("embed"); }
inline std::string fold_variant(bool zero) { return name("fold", {zero}); }
inline std::string norm_variant() { return name("norm"); }
inline std::string post_add_variant() { return name("post_add"); }
inline std::string attn_prep_variant() { return name("attn_prep"); }
inline std::string flash_variant(bool sliding) { return name("flash", {sliding}); }
inline std::string conv_variant() { return name("conv"); }
inline std::string quant_variant(unsigned K) { return name("quant", {K}); }

}  // namespace kernels::lfm3
