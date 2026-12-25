"""Replace the OCR backend ONLY in isolated test checkout. Same WebView API, image limits, data stores."""
from pathlib import Path
import re
root=Path.cwd()
p=root/'app/build.gradle';s=p.read_text()
start=s.index('// Official PaddleOCR Android SDK')
end=s.index('dependencies {',start)
s=s[:start]+s[end:]
for old in ["    implementation files('libs/ppocr-sdk-release.aar')\n","    implementation 'com.microsoft.onnxruntime:onnxruntime-android:1.21.1'\n","    implementation 'org.opencv:opencv:4.11.0'\n"]:
 assert s.count(old)==1,old;s=s.replace(old,'')
s=s.replace('dependencies {','dependencies {\n    implementation \'com.google.mlkit:text-recognition-japanese:16.0.1\'\n',1)
p.write_text(s)
p=root/'app/proguard-rules.pro';s=p.read_text()
for old in ('-keep class ai.onnxruntime.** { *; }\n','-keep class org.opencv.** { *; }\n','-keep class com.paddle.** { *; }\n'):
 assert s.count(old)==1,old;s=s.replace(old,'')
p.write_text(s)
p=root/'app/src/main/java/jp/nekoasuka/studyocr/StudyOcrBridge.kt';s=p.read_text()
old='''import com.paddle.ocr.PaddleOCR
import com.paddle.ocr.PaddleOCRConfig
import com.paddle.ocr.EngineConfig
import com.paddle.ocr.util.OpenCVUtils'''
new='''import com.google.android.gms.tasks.Tasks
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.text.TextRecognition
import com.google.mlkit.vision.text.TextRecognizer
import com.google.mlkit.vision.text.japanese.JapaneseTextRecognizerOptions'''
assert s.count(old)==1;s=s.replace(old,new).replace('private var engine: PaddleOCR?','private var engine: TextRecognizer?')
start=s.index('                val ocr = engine ?: run {')
end=s.index('                val lines = JSONArray()',start)
s=s[:start]+'''                val start = android.os.SystemClock.elapsedRealtime()
                val ocr = engine ?: TextRecognition.getClient(
                    JapaneseTextRecognizerOptions.Builder().build()
                ).also { engine = it }
                val bitmap = BitmapFactory.decodeByteArray(bytes, 0, bytes.size)
                    ?: throw IllegalArgumentException("Invalid image")
                val output = try {
                    // This runs on Dispatchers.IO. Await completion before releasing bitmap.
                    Tasks.await(ocr.process(InputImage.fromBitmap(bitmap, 0)))
                } finally { bitmap.recycle() }
'''+s[end:]
s=s.replace('for (line in output.results)', 'for (line in output.textBlocks.flatMap { it.lines })')
s=s.replace('output.totalTimeMs','android.os.SystemClock.elapsedRealtime() - start')
s=s.replace('engine?.release()','engine?.close()')
s=s.replace('PP-OCRv6 small','ML Kit Japanese')
assert 'com.paddle' not in s and 'OpenCVUtils' not in s and 'PaddleOCR' not in s;p.write_text(s)
# only generated Android copy: official root index.html / PWA files must not be edited.
for name in ('study-ocr.js','index.html'):
 p=root/'app/src/main/assets'/name;s=p.read_text()
 assert 'PP-OCRv6 small' in s
 p.write_text(s.replace('PP-OCRv6 small','ML Kit Japanese'))
print('Bundled ML Kit bridge: same origin, request limits, mutex, async lifecycle, schema, and app package.')
