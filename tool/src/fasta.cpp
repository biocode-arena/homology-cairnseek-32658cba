#include "fasta.hpp"

#include <cctype>
#include <fstream>
#include <stdexcept>

namespace cairn {

namespace {

constexpr const char* kAAOrder = "ARNDCQEGHILKMFPSTWYVX";

} // namespace

uint8_t char_to_aa(char c) {
    switch (std::toupper(static_cast<unsigned char>(c))) {
        case 'A': return 0;
        case 'R': return 1;
        case 'N': return 2;
        case 'D': return 3;
        case 'C': return 4;
        case 'Q': return 5;
        case 'E': return 6;
        case 'G': return 7;
        case 'H': return 8;
        case 'I': return 9;
        case 'L': return 10;
        case 'K': return 11;
        case 'M': return 12;
        case 'F': return 13;
        case 'P': return 14;
        case 'S': return 15;
        case 'T': return 16;
        case 'W': return 17;
        case 'Y': return 18;
        case 'V': return 19;
        default:  return kUnknownAA;
    }
}

char aa_to_char(uint8_t a) {
    return (a < kAlphabetTotal) ? kAAOrder[a] : 'X';
}

std::vector<Sequence> read_fasta(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("failed to open FASTA file: " + path);
    }

    std::vector<Sequence> records;
    std::string line;
    bool in_record = false;

    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        if (line.empty()) {
            continue;
        }
        if (line[0] == '>') {
            size_t start = 1;
            while (start < line.size() && std::isspace(static_cast<unsigned char>(line[start]))) {
                ++start;
            }
            size_t end = start;
            while (end < line.size() && !std::isspace(static_cast<unsigned char>(line[end]))) {
                ++end;
            }
            if (end == start) {
                throw std::runtime_error("empty FASTA header identifier in: " + path);
            }
            Sequence s;
            s.id = line.substr(start, end - start);
            records.push_back(std::move(s));
            in_record = true;
        } else if (in_record) {
            auto& seq = records.back().seq;
            for (char c : line) {
                unsigned char uc = static_cast<unsigned char>(c);
                if (std::isspace(uc) || c == '*' || c == '-') {
                    continue;
                }
                seq.push_back(char_to_aa(c));
            }
        } else {
            throw std::runtime_error("FASTA sequence data before header in: " + path);
        }
    }

    if (records.empty()) {
        throw std::runtime_error("no sequences found in FASTA file: " + path);
    }
    return records;
}

} // namespace cairn
