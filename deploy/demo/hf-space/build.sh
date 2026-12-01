#!/usr/bin/env bash
# Build the static Hugging Face Space: a landing page that opens the demo at asr.openformosa.com.
#   bash deploy/demo/hf-space/build.sh out/
# Why not run the demo inside the Space: the bot check (Turnstile pre-clearance) sets a cookie on openformosa.com,
# and browsers such as Safari do not send it from a page on another site. So the Space links to the demo instead.
set -euo pipefail
OUT="${1:-hf-space-out}"
HERE="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$OUT"
cp "$HERE/index.html" "$HERE/README.md" "$OUT/"
echo "built $OUT"
