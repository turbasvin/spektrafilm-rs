#!/usr/bin/env bash
# Build the spektrafilm C-ABI shared libraries:
#   libspektrafilm_ffi      f32, wgpu/Metal GPU backend (default features)
#   libspektrafilm_ffi_f64  f64, CPU only (--features precision-f64)
# Same convention as the CLI: the f64 build is copied to a "_f64" name.
set -euo pipefail
cd "$(dirname "$0")/.."

case "$(uname -s)" in
  Darwin) prefix=lib; ext=dylib ;;
  MINGW*|MSYS*|CYGWIN*) prefix=; ext=dll ;;
  *) prefix=lib; ext=so ;;
esac
out="${CARGO_TARGET_DIR:-target}/release"

# f64 first so the un-suffixed artifact left behind is the f32 one.
cargo build --release -p spektrafilm-ffi --features precision-f64
cp "$out/${prefix}spektrafilm_ffi.$ext" "$out/${prefix}spektrafilm_ffi_f64.$ext"
cargo build --release -p spektrafilm-ffi

ls -l "$out/${prefix}spektrafilm_ffi.$ext" "$out/${prefix}spektrafilm_ffi_f64.$ext"
