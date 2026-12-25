# Test APK only: Error Prone's IncompatibleModifiers annotation references
# the JDK annotation-processing enum, which is not available at Android runtime.
# It is compile-time metadata, not a test runtime dependency.
-dontwarn javax.lang.model.element.Modifier
# AndroidJUnitRunner discovers the smoke test reflectively.
-keep class jp.nekoasuka.universityexam.StudyOcrInstrumentedTest { *; }
-keepattributes RuntimeVisibleAnnotations,AnnotationDefault
