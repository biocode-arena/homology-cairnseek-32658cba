#pragma once

#include "fasta.hpp"
#include "matrix.hpp"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace cairn {

struct PrefilterParams {
    int k = 4;                   // 4-mer index over 20 standard AA (160,000 buckets)
    int kmer_thresh = 16;        // BLOSUM62/PSSM neighbor threshold for 4-mer generation
    int max_neighbors_per_pos = 32; // cap per query position for predictable latency
    int max_bucket_factor = 16;  // skip postings buckets > factor * mean_bucket_size
    int max_candidates = 2000;   // max target candidates returned per query
    int min_diag_hits = 1;       // 1 for high sensitivity, 2 for huge DB speed
};

struct PrefilterWorkspace {
    std::vector<uint32_t> touched;
    std::vector<uint8_t> seen;
    std::vector<int32_t> best_score;
    std::vector<int32_t> last_diag;
    std::vector<int32_t> diag_acc;
    std::vector<int32_t> diag_hits;
    std::vector<uint32_t> top_ids;
};

// Fast inverted 4-mer index over db.faa for scalable homology prefiltering
// (supports both single-sequence and PSSM profile queries).
class KmerIndex {
public:
    static constexpr int kAlpha = 20;
    static constexpr int kBuckets = kAlpha * kAlpha * kAlpha * kAlpha; // 160,000

    void build(const std::vector<Sequence>& db);

    // Retrieve up to params.max_candidates sorted target indices for a sequence query.
    // Excludes self_id if non-empty.
    void query_seq(const uint8_t* seq, int len,
                   const std::string& self_id,
                   const std::vector<Sequence>& db,
                   const SubMatrix& mat,
                   const PrefilterParams& params,
                   PrefilterWorkspace& ws,
                   std::vector<uint32_t>& out_targets) const;

    // Retrieve up to params.max_candidates sorted target indices for a PSSM profile query.
    // pssm is [len * kAlphabetTotal] scaled by `scale`.
    void query_pssm(const int16_t* pssm, int len, int scale,
                    const std::string& self_id,
                    const std::vector<Sequence>& db,
                    const PrefilterParams& params,
                    PrefilterWorkspace& ws,
                    std::vector<uint32_t>& out_targets) const;

    size_t num_targets() const { return num_targets_; }
    size_t num_postings() const { return postings_.size(); }

private:
    struct Posting {
        uint32_t target_idx;
        uint32_t pos;
    };

    void ensure_ws(PrefilterWorkspace& ws) const;
    void score_bucket(uint32_t hash, int qpos, int kscore, uint32_t self_idx,
                      int max_bucket, PrefilterWorkspace& ws) const;
    void finalize(int max_candidates, int min_diag_hits,
                  PrefilterWorkspace& ws, std::vector<uint32_t>& out_targets) const;

    size_t num_targets_ = 0;
    size_t mean_bucket_ = 1;
    std::vector<uint32_t> offsets_; // size kBuckets + 1
    std::vector<Posting> postings_;
    std::unordered_map<std::string, uint32_t> id_to_idx_;
};

} // namespace cairn
