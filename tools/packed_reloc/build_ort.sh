#!/usr/bin/env bash
set -euo pipefail
abi="$1"
kind="$2"
model_dir="$3"
out="$4"
ndk="$ANDROID_HOME/ndk/27.2.12479018"
export ANDROID_NDK_HOME="$ndk"
strip="$ndk/toolchains/llvm/prebuilt/linux-x86_64/bin/llvm-strip"
readelf="$ndk/toolchains/llvm/prebuilt/linux-x86_64/bin/llvm-readelf"
mkdir -p "$out"
case "$abi" in
  arm64-v8a) triple=aarch64-linux-android ;;
  armeabi-v7a) triple=arm-linux-androideabi ;;
  x86_64) triple=x86_64-linux-android ;;
  *) exit 2;;
esac
if [[ "$kind" == ort ]]; then
  git clone --depth 1 --branch v1.21.1 --recursive --shallow-submodules https://github.com/microsoft/onnxruntime.git ort-src
  # CPU execution provider only; preserve FP32 kernels and exception handling.
  cd ort-src
  # GitLab regenerated the zip container; use the exact upstream Git commit instead.
  eigen_commit=1d8b82b0740839c0de7f1242a3585e3390ff5f33
  git init --quiet eigen-pinned
  git -C eigen-pinned remote add origin https://gitlab.com/libeigen/eigen.git
  git -C eigen-pinned fetch --depth 1 origin "$eigen_commit"
  git -C eigen-pinned checkout --detach FETCH_HEAD
  test "$(git -C eigen-pinned rev-parse HEAD)" = "$eigen_commit"
  bash build.sh --config MinSizeRel --build_dir "$PWD/build-lab" \
    --android --android_abi "$abi" --android_api 28 --android_sdk_path "$ANDROID_HOME" \
    --android_ndk_path "$ndk" --android_cpp_shared --build_java --build_shared_lib \
    --minimal_build --disable_ml_ops --include_ops_by_config "$model_dir/required_operators_and_types.config" \
    --enable_reduced_operator_type_support --enable_lto --skip_tests --parallel 2 --cmake_generator Ninja --cmake_extra_defines ANDROID_SUPPORT_FLEXIBLE_PAGE_SIZES=ON "FETCHCONTENT_SOURCE_DIR_EIGEN=$PWD/eigen-pinned" "CMAKE_SHARED_LINKER_FLAGS=-Wl,--pack-dyn-relocs=android+relr -Wl,--use-android-relr-tags" "CMAKE_MODULE_LINKER_FLAGS=-Wl,--pack-dyn-relocs=android+relr -Wl,--use-android-relr-tags"
  for lib in libonnxruntime.so libonnxruntime4j_jni.so; do
    f="$(find build-lab -type f -name "$lib" -print -quit)"
    test -n "$f";cp "$f" "$out/$lib";"$strip" --strip-unneeded "$out/$lib"
  done
else
  exit 2
fi
for f in "$out/"*.so; do
  ls -l "$f"
  "$readelf" -h "$f"
  "$readelf" -d "$f" | grep NEEDED || true
done
