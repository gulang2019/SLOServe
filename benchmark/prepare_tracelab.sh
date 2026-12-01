#!/usr/bin/env bash
# Download the TraceLab v0.0.1 coding-agent trace used by the memory and routing simulator
# and verify its checksum. The file lands where benchmark/tracelab.py looks by default.
#
# Dataset: https://github.com/uw-syfi/TraceLab (CC BY 4.0)
set -euo pipefail

URL=https://github.com/uw-syfi/TraceLab/releases/download/v0.0.1/syfi_coding_trace.jsonl.gz
SHA256=9d265eae69a31cae203848bea936f018148eed7ca8bf56050c5abe96da0b4e6b
DEST="$(cd "$(dirname "$0")/.." && pwd)/assets/datasets/tracelab/syfi_coding_trace.jsonl.gz"

check() { echo "$SHA256  $1" | sha256sum --check --status; }

if [[ -f "$DEST" ]] && check "$DEST"; then
    echo "already present: $DEST"
    exit 0
fi
mkdir -p "$(dirname "$DEST")"
curl -L --fail -o "$DEST.part" "$URL"
if ! check "$DEST.part"; then
    echo "checksum mismatch for $URL" >&2
    rm -f "$DEST.part"
    exit 1
fi
mv "$DEST.part" "$DEST"
echo "downloaded: $DEST"
