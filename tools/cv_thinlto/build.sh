#!/usr/bin/env bash
set -euo pipefail
abi="$1";out="$2";reference="$3"
ndk="$ANDROID_HOME/ndk/27.2.12479018"
bin="$ndk/toolchains/llvm/prebuilt/linux-x86_64/bin"
mkdir -p "$out"
git clone --depth 1 --branch 4.11.0 https://github.com/opencv/opencv.git cv-src
test -s "$reference/cv.exports"
cp "$reference/cv.exports" cv-jni.exports
# Keep identical Java JNI entry points and CPU/image codec modules.
# Hide the separate OpenCV C++ public API: this application does not link to it.
link="-Wl,--version-script=$PWD/cv-jni.exports -Wl,--gc-sections -Wl,--icf=safe"
cmake -S cv-src -B cv-build -G Ninja \
  -DCMAKE_TOOLCHAIN_FILE="$ndk/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI="$abi" -DANDROID_PLATFORM=android-28 -DANDROID_STL=c++_shared -DANDROID_SUPPORT_FLEXIBLE_PAGE_SIZES=ON \
  -DCMAKE_BUILD_TYPE=Release -DENABLE_THIN_LTO=ON -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -DBUILD_LIST=core,imgproc,imgcodecs,java \
  -DBUILD_SHARED_LIBS=OFF -DBUILD_FAT_JAVA_LIB=OFF -DBUILD_JAVA=ON \
  -DBUILD_ANDROID_PROJECTS=ON -DANDROID_PROJECTS_BUILD_TYPE=GRADLE -DBUILD_ANDROID_EXAMPLES=OFF -DBUILD_KOTLIN_EXTENSIONS=OFF \
  -DBUILD_TESTS=OFF -DBUILD_PERF_TESTS=OFF -DBUILD_EXAMPLES=OFF -DBUILD_DOCS=OFF \
  -DBUILD_WITH_DEBUG_INFO=OFF -DWITH_OPENCL=OFF -DWITH_ITT=OFF -DWITH_IPP=OFF \
  -DWITH_JPEG=ON -DBUILD_JPEG=ON -DWITH_PNG=ON -DBUILD_PNG=ON -DBUILD_ZLIB=ON \
  -DWITH_TIFF=OFF -DWITH_WEBP=OFF -DWITH_OPENJPEG=OFF -DWITH_JASPER=OFF -DWITH_OPENEXR=OFF -DWITH_AVIF=OFF -DWITH_GIF=OFF \
  -DWITH_IMGCODEC_HDR=OFF -DWITH_IMGCODEC_SUNRASTER=OFF -DWITH_IMGCODEC_PXM=OFF -DWITH_IMGCODEC_PFM=OFF -DWITH_IMGCODEC_GIF=OFF -DWITH_GDAL=OFF -DWITH_GDCM=OFF \
  -DANDROID_SDK_ROOT="$ANDROID_HOME" -DANDROID_SDK="$ANDROID_HOME" \
  "-DCMAKE_MODULE_LINKER_FLAGS=$link" "-DCMAKE_SHARED_LINKER_FLAGS=$link"
# Do not accept silently ignored LTO or altered fast-math behavior.
python - <<'PYCHECKLTO'
import json,pathlib
commands=json.loads(pathlib.Path('cv-build/compile_commands.json').read_text())
core=[c for c in commands if '/modules/core/' in c['file'] and c['file'].endswith(('.cpp','.cc'))]
assert core and any('-flto=thin' in c['command'] for c in core),'ThinLTO was not enabled'
assert all('-ffast-math' not in c['command'] for c in core),'No new fast-math changes'
PYCHECKLTO
cmake --build cv-build --target opencv_java --parallel 2
f="$(find cv-build -type f -name libopencv_java4.so -print -quit)"
test -n "$f";cp "$f" "$out/libopencv_java4.so";"$bin/llvm-strip" --strip-unneeded "$out/libopencv_java4.so"
export bin reference out
python - <<'PYCHECK'
import subprocess,os,pathlib,json
d=pathlib.Path(os.environ['out'])
wanted=set(json.loads((pathlib.Path(os.environ['reference'])/'dex-jni.json').read_text())['symbols'])
text=subprocess.check_output([os.environ['bin']+'/llvm-nm','-D','--defined-only',str(d/'libopencv_java4.so')],text=True)
actual={line.split()[-1].split('@')[0] for line in text.splitlines() if line.split()}
missing=sorted(wanted-actual)
result={'native_bytes':(d/'libopencv_java4.so').stat().st_size,'wanted':len(wanted),'missing':missing,'export_count':len(actual)}
(d/'reachable-size.json').write_text(json.dumps(result,indent=2));print(result)
assert not missing,missing
PYCHECK

