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
    --android_ndk_path "$ndk" --build_java --build_shared_lib \
    --minimal_build --disable_ml_ops --include_ops_by_config "$model_dir/required_operators_and_types.config" \
    --enable_reduced_operator_type_support --enable_lto --skip_tests --parallel 2 --cmake_generator Ninja --cmake_extra_defines ANDROID_STL=c++_static ANDROID_SUPPORT_FLEXIBLE_PAGE_SIZES=ON "FETCHCONTENT_SOURCE_DIR_EIGEN=$PWD/eigen-pinned"
  for lib in libonnxruntime.so libonnxruntime4j_jni.so; do
    f="$(find build-lab -type f -name "$lib" -print -quit)"
    test -n "$f";cp "$f" "$out/$lib";"$strip" --strip-unneeded "$out/$lib"
  done
elif [[ "$kind" == cv ]]; then
  git clone --depth 1 --branch 4.11.0 https://github.com/opencv/opencv.git cv-src
  # Same decoder/resize/contours/perspective processing as the official SDK.
  # Keep all default image codecs; omit unrelated CV modules.
  cmake -S cv-src -B cv-build -G Ninja \
    -DCMAKE_TOOLCHAIN_FILE="$ndk/build/cmake/android.toolchain.cmake" \
    -DANDROID_ABI="$abi" -DANDROID_PLATFORM=android-28 -DANDROID_STL=c++_shared -DANDROID_SUPPORT_FLEXIBLE_PAGE_SIZES=ON \
    -DCMAKE_BUILD_TYPE=Release -DBUILD_LIST=core,imgproc,imgcodecs,java \
    -DBUILD_SHARED_LIBS=OFF -DBUILD_FAT_JAVA_LIB=ON -DBUILD_JAVA=ON \
    -DBUILD_ANDROID_PROJECTS=ON -DANDROID_PROJECTS_BUILD_TYPE=GRADLE -DBUILD_ANDROID_EXAMPLES=OFF -DBUILD_KOTLIN_EXTENSIONS=OFF \
    -DBUILD_TESTS=OFF -DBUILD_PERF_TESTS=OFF -DBUILD_EXAMPLES=OFF -DBUILD_DOCS=OFF \
    -DBUILD_WITH_DEBUG_INFO=OFF -DWITH_OPENCL=OFF -DWITH_ITT=OFF -DWITH_IPP=OFF \
    -DANDROID_SDK_ROOT="$ANDROID_HOME" -DANDROID_SDK="$ANDROID_HOME"
  cmake --build cv-build --target opencv_java --parallel 2
  f="$(find cv-build -type f -name libopencv_java4.so -print -quit)"
  test -n "$f";cp "$f" "$out/libopencv_java4.so";"$strip" --strip-unneeded "$out/libopencv_java4.so"
  cp "$ndk/toolchains/llvm/prebuilt/linux-x86_64/sysroot/usr/lib/$triple/libc++_shared.so" "$out/libc++_shared.so"
else
  exit 2
fi
for f in "$out/"*.so; do
  ls -l "$f"
  "$readelf" -h "$f"
  "$readelf" -d "$f" | grep NEEDED || true
done

