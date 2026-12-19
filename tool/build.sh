#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
CXX=""
if command -v g++ >/dev/null 2>&1; then
    CXX="$(command -v g++)"
elif [ -x /opt/nbb-agent-env/bin/g++ ]; then
    CXX="/opt/nbb-agent-env/bin/g++"
else
    echo "error: g++ not found" >&2
    exit 1
fi

mkdir -p "$SCRIPT_DIR/bin"
"$CXX" -O3 -std=c++17 -pthread -Wall -Wextra -Wpedantic \
    "$SCRIPT_DIR/src/fasta.cpp" \
    "$SCRIPT_DIR/src/matrix.cpp" \
    "$SCRIPT_DIR/src/align.cpp" \
    "$SCRIPT_DIR/src/compbias.cpp" \
    "$SCRIPT_DIR/src/prefilter.cpp" \
    "$SCRIPT_DIR/src/profile.cpp" \
    "$SCRIPT_DIR/src/pp_align.cpp" \
    "$SCRIPT_DIR/src/stats.cpp" \
    "$SCRIPT_DIR/src/main.cpp" \
    -o "$SCRIPT_DIR/bin/cairnseek"
