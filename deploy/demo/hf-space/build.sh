#!/usr/bin/env bash
# Build the static Hugging Face Space: the demo page with its API pointed at the GPU host.
#   bash deploy/demo/hf-space/build.sh https://asr.openformosa.com out/
set -euo pipefail
API="${1:-https://asr.openformosa.com}"; OUT="${2:-hf-space-out}"
HERE="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$OUT"
sed "s#<meta name=\"bb-api\" content=\"\">#<meta name=\"bb-api\" content=\"$API\">#" "$HERE/../web/index.html" > "$OUT/index.html"
cp "$HERE/README.md" "$OUT/README.md"
grep -q "content=\"$API\"" "$OUT/index.html" && echo "built $OUT (API $API)"
