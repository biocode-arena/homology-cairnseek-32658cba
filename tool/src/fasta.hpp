#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace cairn {

constexpr int kAlphaSize = 20;
constexpr int kAlphabetTotal = 21; // 0..19 standard AA (ARNDCQEGHILKMFPSTWYV), 20 = X
constexpr uint8_t kUnknownAA = 20;

struct Sequence {
    std::string id;
    std::vector<uint8_t> seq;
};

// Map ASCII residue to 0..19 (NCBI ARNDCQEGHILKMFPSTWYV order), or 20 for X/ambiguous.
uint8_t char_to_aa(char c);
char aa_to_char(uint8_t a);

// Parse a FASTA file into Sequence records. Record ID is the first whitespace-delimited token after '>'.
std::vector<Sequence> read_fasta(const std::string& path);

} // namespace cairn
