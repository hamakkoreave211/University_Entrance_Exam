#!/usr/bin/env bash
set -euo pipefail
abi="$1";out="$2";reference="$3"
ndk="$ANDROID_HOME/ndk/27.2.12479018"
bin="$ndk/toolchains/llvm/prebuilt/linux-x86_64/bin"
mkdir -p "$out"
git clone --depth 1 --branch 4.11.0 https://github.com/opencv/opencv.git cv-src
cat > cv-jni.exports <<'EOF'
{
  global:
    Java_org_opencv_*;
    JNI_OnLoad;
    JNI_OnUnload;
  local:
    *;
};
EOF
# Keep identical Java JNI entry points and CPU/image codec modules.
# Hide the separate OpenCV C++ public API: this application does not link to it.
link="-Wl,--version-script=$PWD/cv-jni.exports -Wl,--gc-sections"
cmake -S cv-src -B cv-build -G Ninja \
  -DCMAKE_TOOLCHAIN_FILE="$ndk/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI="$abi" -DANDROID_PLATFORM=android-28 -DANDROID_STL=c++_shared -DANDROID_SUPPORT_FLEXIBLE_PAGE_SIZES=ON \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_LIST=core,imgproc,imgcodecs,java \
  -DBUILD_SHARED_LIBS=OFF -DBUILD_FAT_JAVA_LIB=OFF -DBUILD_JAVA=ON \
  -DBUILD_ANDROID_PROJECTS=ON -DANDROID_PROJECTS_BUILD_TYPE=GRADLE -DBUILD_ANDROID_EXAMPLES=OFF -DBUILD_KOTLIN_EXTENSIONS=OFF \
  -DBUILD_TESTS=OFF -DBUILD_PERF_TESTS=OFF -DBUILD_EXAMPLES=OFF -DBUILD_DOCS=OFF \
  -DBUILD_WITH_DEBUG_INFO=OFF -DWITH_OPENCL=OFF -DWITH_ITT=OFF -DWITH_IPP=OFF \
  -DANDROID_SDK_ROOT="$ANDROID_HOME" -DANDROID_SDK="$ANDROID_HOME" \
  "-DCMAKE_MODULE_LINKER_FLAGS=$link" "-DCMAKE_SHARED_LINKER_FLAGS=$link"
cmake --build cv-build --target opencv_java --parallel 2
f="$(find cv-build -type f -name libopencv_java4.so -print -quit)"
test -n "$f";cp "$f" "$out/libopencv_java4.so";"$bin/llvm-strip" --strip-unneeded "$out/libopencv_java4.so"
export bin reference out
python - <<'PY'
import subprocess,os,pathlib,json
def exports(p):
    text=subprocess.check_output([os.environ['bin']+'/llvm-nm','-D','--defined-only',p],text=True)
    return {line.split()[-1] for line in text.splitlines() if line.split() and (line.split()[-1].startswith('Java_') or line.split()[-1].startswith('JNI_'))}
old=pathlib.Path(os.environ['reference'])/'libopencv_java4.so';new=pathlib.Path(os.environ['out'])/'libopencv_java4.so'
missing=sorted(exports(old)-exports(new))
data={'original_reduced_bytes':old.stat().st_size,'jni_only_bytes':new.stat().st_size,'jni_exports_before':len(exports(old)),'jni_exports_after':len(exports(new)),'missing_jni_exports':missing}
(pathlib.Path(os.environ['out'])/'jni-size.json').write_text(json.dumps(data,indent=2))
print(data)
assert not missing,missing
assert new.stat().st_size<old.stat().st_size,'No incremental size gain'
PY
