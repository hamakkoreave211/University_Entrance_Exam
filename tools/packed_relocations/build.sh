#!/usr/bin/env bash
set -euo pipefail
abi="$1";out="$2";reference="$3"
ndk="$ANDROID_HOME/ndk/27.2.12479018"
bin="$ndk/toolchains/llvm/prebuilt/linux-x86_64/bin"
mkdir -p "$out"
git clone --depth 1 --branch 4.11.0 https://github.com/opencv/opencv.git cv-src
# This app has only imdecode in the retained Java JNI surface. No image
# encoding JNI entry is present; all export/copy functions use Android/JS.
python - "$reference/dex-jni.json" <<'PYSURFACE'
import json,sys
s=json.load(open(sys.argv[1]))['symbols']
assert any('Imgcodecs_imdecode_' in x for x in s)
assert all('Imgcodecs_' not in x or 'Imgcodecs_imdecode_' in x for x in s),s
PYSURFACE
test "$(git -C cv-src hash-object modules/imgcodecs/src/loadsave.cpp)" = ec25f8c6101984b0de9d6f9ee6a22519d9384aa6
python - <<'PYCODECS'
from pathlib import Path
import re
p=Path('cv-src/modules/imgcodecs/src/loadsave.cpp');s=p.read_text()
t,n=re.subn(r'^([ \t]*)encoders\.push_back\([^\n]*\);[ \t]*$',r'\1/* Encoder registration not reachable from the APK JNI surface. */',s,flags=re.M)
assert n==20,n
assert [l for l in s.splitlines() if 'decoders.push_back' in l]==[l for l in t.splitlines() if 'decoders.push_back' in l]
p.write_text(t)
PYCODECS
git -C cv-src diff --stat
test -s "$reference/cv.exports"
cp "$reference/cv.exports" cv-jni.exports
# Keep identical Java JNI entry points and CPU/image codec modules.
# Hide the separate OpenCV C++ public API: this application does not link to it.
link="-Wl,--version-script=$PWD/cv-jni.exports -Wl,--gc-sections -Wl,--icf=safe -Wl,--pack-dyn-relocs=android+relr -Wl,--use-android-relr-tags"
# Append -Oz only to the actual C/C++ compilation, after any OpenCV
# release defaults. The pinned exact decoder/CPU arithmetic is unchanged.
cat > "$PWD/size-compiler.sh" <<'LAUNCHER'
#!/usr/bin/env bash
set -euo pipefail
printf '1\n' >> "${SIZE_COMPILE_LOG:?}"
exec "$@" -Oz -fno-fast-math
LAUNCHER
chmod +x "$PWD/size-compiler.sh"
export SIZE_COMPILE_LOG="$PWD/size-compile.log"
: > "$SIZE_COMPILE_LOG"
cmake -S cv-src -B cv-build -G Ninja \
  -DCMAKE_TOOLCHAIN_FILE="$ndk/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI="$abi" -DANDROID_PLATFORM=android-28 -DANDROID_STL=c++_shared -DANDROID_SUPPORT_FLEXIBLE_PAGE_SIZES=ON \
  "-DCMAKE_C_COMPILER_LAUNCHER=$PWD/size-compiler.sh" "-DCMAKE_CXX_COMPILER_LAUNCHER=$PWD/size-compiler.sh" \
  -DCMAKE_BUILD_TYPE=Release -DENABLE_THIN_LTO=OFF -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -DBUILD_LIST=core,imgproc,imgcodecs,java \
  -DBUILD_SHARED_LIBS=OFF -DBUILD_FAT_JAVA_LIB=OFF -DBUILD_JAVA=ON \
  -DBUILD_ANDROID_PROJECTS=ON -DANDROID_PROJECTS_BUILD_TYPE=GRADLE -DBUILD_ANDROID_EXAMPLES=OFF -DBUILD_KOTLIN_EXTENSIONS=OFF \
  -DBUILD_TESTS=OFF -DBUILD_PERF_TESTS=OFF -DBUILD_EXAMPLES=OFF -DBUILD_DOCS=OFF \
  -DBUILD_WITH_DEBUG_INFO=OFF -DWITH_OPENCL=OFF -DWITH_ITT=OFF -DWITH_IPP=OFF \
  -DWITH_JPEG=ON -DBUILD_JPEG=ON -DWITH_PNG=ON -DBUILD_PNG=ON -DBUILD_ZLIB=ON \
  -DWITH_TIFF=OFF -DWITH_WEBP=OFF -DWITH_OPENJPEG=OFF -DWITH_JASPER=OFF -DWITH_OPENEXR=OFF -DWITH_AVIF=OFF -DWITH_GIF=OFF \
  -DWITH_IMGCODEC_HDR=OFF -DWITH_IMGCODEC_SUNRASTER=OFF -DWITH_IMGCODEC_PXM=OFF -DWITH_IMGCODEC_PFM=OFF -DWITH_IMGCODEC_GIF=OFF -DWITH_GDAL=OFF -DWITH_GDCM=OFF \
  -DANDROID_SDK_ROOT="$ANDROID_HOME" -DANDROID_SDK="$ANDROID_HOME" \
  "-DCMAKE_C_FLAGS=-ffunction-sections -fdata-sections" "-DCMAKE_CXX_FLAGS=-ffunction-sections -fdata-sections" \
  "-DCMAKE_MODULE_LINKER_FLAGS=$link" "-DCMAKE_SHARED_LINKER_FLAGS=$link"
# Do not accept silently ignored section GC or altered fast-math behavior.
python - <<'PYCHECKLTO'
import json,pathlib
commands=json.loads(pathlib.Path('cv-build/compile_commands.json').read_text())
core=[c for c in commands if '/modules/core/' in c['file'] and c['file'].endswith(('.cpp','.cc'))]
assert core and all('-ffunction-sections' in c['command'] and '-fdata-sections' in c['command'] for c in core),'section GC unavailable'
assert all('-ffast-math' not in c['command'] for c in core),'No new fast-math changes'
PYCHECKLTO
cmake --build cv-build --target opencv_java --parallel 2
test "$(wc -l < "$SIZE_COMPILE_LOG")" -gt 200
echo "Size-optimized compilation units: $(wc -l < "$SIZE_COMPILE_LOG")"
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

