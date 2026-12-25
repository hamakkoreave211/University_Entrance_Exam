#!/usr/bin/env bash
set -euo pipefail
abi="$1"
case "$abi" in
arm64-v8a) triple=aarch64-linux-android;;
armeabi-v7a) triple=armv7a-linux-androideabi;;
x86_64) triple=x86_64-linux-android;;
*) exit 1;;
esac
bin="$ANDROID_HOME/ndk/27.2.12479018/toolchains/llvm/prebuilt/linux-x86_64/bin"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
curl --fail --silent --show-error --location --retry 3 --output "$tmp/onnxruntime_c_api.h" https://raw.githubusercontent.com/microsoft/onnxruntime/v1.21.1/include/onnxruntime/core/session/onnxruntime_c_api.h
test "$(git hash-object "$tmp/onnxruntime_c_api.h")" = b2f3d95e00a88a348b4590fb16ff153cdfa10a29
dest="app/src/main/jniLibs/$abi"
mkdir -p "$dest"
"$bin/clang" --target="${triple}28" -std=c11 -O3 -fno-fast-math -fPIC -fvisibility=hidden -ffunction-sections -fdata-sections -I"$tmp" -shared tools/ctc_top1/scan.c -Wl,--gc-sections -Wl,--no-undefined -Wl,-z,max-page-size=16384 -Wl,-soname,libneko_ctc.so -o "$dest/libneko_ctc.so"
"$bin/llvm-strip" --strip-unneeded "$dest/libneko_ctc.so"
"$bin/llvm-nm" -D --defined-only "$dest/libneko_ctc.so" | grep 'Java_ai_onnxruntime_ExactTop1_scan'
"$bin/llvm-readelf" -d "$dest/libneko_ctc.so"
stat -c '%s bytes' "$dest/libneko_ctc.so"
