#!/bin/sh
set -e
cd "$(dirname "$0")"
cargo build --lib --target wasm32-unknown-unknown --release "$@"
mkdir -p dist
cp target/wasm32-unknown-unknown/release/segue.wasm dist/segue.wasm
ls -l dist/segue.wasm
