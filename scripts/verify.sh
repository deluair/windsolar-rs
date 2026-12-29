#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

echo "[1/4] Checking zero .github/workflows files..."
if find . -path '*/.github/workflows/*' -o -path './.github/workflows' | grep -q .; then
    echo "ERROR: .github/workflows files are forbidden (local CI only)." >&2
    exit 1
fi

echo "[2/4] Checking cargo fmt..."
cargo fmt --all -- --check

echo "[3/4] Running cargo clippy..."
cargo clippy --workspace --all-targets -- -D warnings

echo "[4/4] Running release test suite..."
cargo test --workspace --release

echo "All local verification checks passed."
