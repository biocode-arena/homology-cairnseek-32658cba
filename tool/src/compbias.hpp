#pragma once

#include "fasta.hpp"
#include "matrix.hpp"

#include <cstdint>
#include <vector>

namespace cairn {

// Compute sequence-level amino acid composition bias adjustment (local sliding window)
// and produce a scaled int16_t PSSM pssm[i * kAlphabetTotal + a].
// mode:
//   0 = raw matrix * scale (no bias correction)
//   1 = MMseqs2-style scalar per-position local AA bias correction
//   2 = per-target-residue local window expected-score subtraction
//   3 = Bayesian local log-odds composition shift: S - (1/lam) * log(f_loc(a) / bg(a))
void build_seq_pssm(const uint8_t* seq, int len,
                    const SubMatrix& mat,
                    int scale,
                    int window,
                    double bias_strength,
                    int mode,
                    std::vector<int16_t>& pssm_out);

// Compute low-complexity mask (SEG-like Shannon entropy threshold over sliding window).
// Returns mask[i] = 1 if position i is low-complexity, 0 otherwise.
std::vector<uint8_t> compute_low_complexity_mask(const uint8_t* seq, int len,
                                                 int window = 12,
                                                 double entropy_thresh = 2.2);

// Compute symmetric HMMER3-style null2 compositional bias correction (in raw score units)
// for a local alignment between query PSSM (or sequence) and target sequence.
double compute_null2_bias(const int16_t* q_pssm, int qlen,
                          const uint8_t* t, int tlen,
                          const std::vector<int>& q_to_t,
                          const SubMatrix& mat,
                          double eff_lambda,
                          int scale,
                          double alpha_prior = 1.0);

// Compute sequence-sequence Markov-scaled target frequency matrix P^t from BLOSUM62
// so we can cleanly derive more divergent matrices (e.g., t=1.5, 2.0) with no extra tables.
SubMatrix derive_scaled_matrix(const SubMatrix& base, double power_t);

// Compute exact implied background probabilities and target frequencies P_ij = p_i p_j exp(lam * s_ij)
// for a substitution matrix (used for matrix-induced pseudocounts and null2).
void compute_matrix_probs(SubMatrix& mat);

} // namespace cairn
