from pathlib import Path
p=Path("app/proguard-rules.pro");s=p.read_text()
old="-keep class com.paddle.** { *; }"
assert s.count(old)==1
new="""-keep,allowshrinking class com.paddle.** { *; }
-keep class com.paddle.ocr.**Config* { *; }
-keep class com.paddle.ocr.model.** { *; }
-keep class com.paddle.ocr.**$Companion { *; }"""
p.write_text(s.replace(old,new))
