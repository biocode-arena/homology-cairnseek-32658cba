#pragma once

#include "fasta.hpp"
#include "matrix.hpp"

#include <cstdint>
#include <vector>

namespace cairn {

struct GapParams {
    int open = 11;   // penalty for initiating a gap (first gap residue costs open + extend)
    int extend = 1;  // penalty per additional gap residue
};

struct AlignResult {
    int32_t score = 0;
    int q_start = 0;
    int q_end = 0;   // inclusive 0-based
    int t_start = 0;
    int t_end = 0;   // inclusive 0-based
};

struct StripedProfile16 {
    int qlen = 0;
    int seg_len = 0;
    int alpha = kAlphabetTotal;
    // Aligned to 32 bytes for AVX2; size = alpha * seg_len * 16.
    std::vector<int16_t> data_raw;
    int16_t* data = nullptr;

    void allocate(int qlen_, int alpha_ = kAlphabetTotal);
};

struct AlignWorkspace {
    std::vector<int32_t> H;
    std::vector<int32_t> E;
    // 32-byte aligned buffers for striped int16_t SW
    std::vector<int16_t> v_raw;
    int16_t* vHLoad = nullptr;
    int16_t* vHStore = nullptr;
    int16_t* vE = nullptr;
    int seg_cap = 0;

    void ensure_striped(int seg_len);
};

// Runtime check for AVX2 support.
bool cpu_has_avx2();

// Build a striped int16_t query profile from a sequence and integer matrix.
void build_striped_profile_seq(const uint8_t* q, int qlen,
                               const SubMatrix& mat,
                               int scale,
                               StripedProfile16& prof);

// Build a striped int16_t query profile from a position-specific score table
// pssm[i * kAlphabetTotal + a] (int16_t).
void build_striped_profile_pssm(const int16_t* pssm, int qlen,
                                StripedProfile16& prof);

// Exact local affine-gap Smith-Waterman (Gotoh, 1982) score (scalar int32_t).
int32_t sw_local_score(const uint8_t* q, int qlen,
                       const uint8_t* t, int tlen,
                       const SubMatrix& mat,
                       const GapParams& gap,
                       AlignWorkspace& ws);

// Exact local affine-gap SW with a position-specific score matrix pssm[i * kAlphabetTotal + a].
int32_t sw_local_pssm_scalar(const int16_t* pssm, int qlen,
                             const uint8_t* t, int tlen,
                             const GapParams& gap,
                             AlignWorkspace& ws);

// Fast striped int16_t Gotoh local SW (AVX2 dispatched at runtime, scalar fallback).
// Returns INT32_MAX if the int16_t score might have saturated (>= 30000).
int32_t sw_local_striped16(const StripedProfile16& prof,
                           const uint8_t* t, int tlen,
                           const GapParams& gap,
                           AlignWorkspace& ws,
                           bool use_avx2);

// Exact local Gotoh SW with endpoint coordinates (score + inclusive 0-based start/end).
AlignResult sw_local_pssm_align(const int16_t* pssm, int qlen,
                                const uint8_t* t, int tlen,
                                const GapParams& gap,
                                std::vector<int>& q_aligned_to_t);

// Same as above, without returning per-column mapping (just score + endpoints).
AlignResult sw_local_pssm_endpoints(const int16_t* pssm, int qlen,
                                    const uint8_t* t, int tlen,
                                    const GapParams& gap);

} // namespace cairn
