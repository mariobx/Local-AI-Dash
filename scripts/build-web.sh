#!/usr/bin/env bash
# Builds the browser version of the GUI into crates/murmur-daemon/web-dist, where
# `cargo build -p murmur-daemon --features web-ui` picks it up.
# Needs: rustup target add wasm32-unknown-unknown
#        cargo install wasm-bindgen-cli --version <the wasm-bindgen version in Cargo.lock>
set -euo pipefail
cd "$(dirname "$0")/.."

out=crates/murmur-daemon/web-dist

cargo build --release --target wasm32-unknown-unknown -p murmur-gui --bin murmur-web --features web "$@"
mkdir -p "$out"
wasm-bindgen --target web --no-typescript --out-dir "$out" \
  "${CARGO_TARGET_DIR:-target}/wasm32-unknown-unknown/release/murmur-web.wasm"
cp crates/murmur-gui/web/index.html crates/murmur-gui/web/start.js "$out/"
# The daemon embeds the compressed files.
gzip -9 -n -f "$out/index.html" "$out/start.js" "$out/murmur-web.js" "$out/murmur-web_bg.wasm"
ls -l "$out"
