#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -ne 4 ]; then
    echo "usage: $0 <queries.faa> <db.faa> <out.tsv> <threads>" >&2
    exit 2
fi

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
BIN="$SCRIPT_DIR/bin/cairnseek"
if [ ! -x "$BIN" ]; then
    "$SCRIPT_DIR/build.sh"
fi

OUT_DIR="$(dirname "$3")"
if [ -n "$OUT_DIR" ] && [ ! -d "$OUT_DIR" ]; then
    mkdir -p "$OUT_DIR"
fi

exec "$BIN" "$1" "$2" "$3" "$4"
