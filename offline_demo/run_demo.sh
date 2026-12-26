#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [ ! -f "$DIR/bundle/app.html" ]; then
  echo "Building offline bundle..."
  python3 "$DIR/download_bundle.py" --input "$DIR/engine_app.html" --out "$DIR/bundle"
fi

exec python3 "$DIR/serve.py" "$@"
