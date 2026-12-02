#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
cargo build --release
exec ./target/release/mesa-llvmpipe-physical-load shader.comp.spv "$@"
