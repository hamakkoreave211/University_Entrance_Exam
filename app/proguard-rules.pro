# Native bindings use Java names/signatures. Preserve the complete JNI APIs.
-keep class ai.onnxruntime.** { *; }
-keep class org.opencv.** { *; }
# Official OCR SDK and WebView bridges use reflection/JNI.
-keep class com.paddle.** { *; }
-keep class jp.nekoasuka.universityexam.MainActivity { *; }
-keep class jp.nekoasuka.universityexam.MainActivity$* { *; }
-keep class jp.nekoasuka.studyocr.** { *; }
