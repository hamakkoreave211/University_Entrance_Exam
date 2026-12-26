// Line-level JNI bridge prototype. Native recognition remains exactly V48.
// Image segmentation, camera, page assembly and formal app wiring are separate.
#include <jni.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <limits.h>
extern void *neko_v47_open(const char*,const char*,const char*);
extern void neko_v47_close(void*);
extern const char *neko_v47_label(void*,int);
extern int neko_v3_prepare_rgb(const uint8_t*,size_t,int,int,size_t,float*,size_t,int*);
extern int neko_v49_decode(void*,const float*,int,int,int*,int,int,int,double,double,double,double,int,int,int*);
enum {WIDTH=4096,HEIGHT=48,MAX_RGB=64*1024*1024,MAX_DIM=32768,MAX_TOKENS=WIDTH/8};
static void error(JNIEnv*e,const char*kind,const char*msg){
 if((*e)->ExceptionCheck(e))return;
 jclass c=(*e)->FindClass(e,kind);if(c){(*e)->ThrowNew(e,c,msg);(*e)->DeleteLocalRef(e,c);}
}
JNIEXPORT jlong JNICALL Java_jp_nekoasuka_studyocr_NekoOcrLine_nativeOpen(JNIEnv*e,jclass cls,jstring v,jstring h,jstring g){
 (void)cls;if(!v||!h){error(e,"java/lang/IllegalArgumentException","model path missing");return 0;}
 const char*vp=(*e)->GetStringUTFChars(e,v,NULL);if(!vp)return 0;
 const char*hp=(*e)->GetStringUTFChars(e,h,NULL);if(!hp){(*e)->ReleaseStringUTFChars(e,v,vp);return 0;}
 const char*gp=g?(*e)->GetStringUTFChars(e,g,NULL):NULL;
 if(g&&!gp){(*e)->ReleaseStringUTFChars(e,h,hp);(*e)->ReleaseStringUTFChars(e,v,vp);return 0;}
 void*p=neko_v47_open(vp,hp,gp);if(gp)(*e)->ReleaseStringUTFChars(e,g,gp);
 (*e)->ReleaseStringUTFChars(e,h,hp);(*e)->ReleaseStringUTFChars(e,v,vp);
 if(!p)error(e,"java/io/IOException","OCR model load failed");
 return (jlong)(uintptr_t)p;
}
JNIEXPORT void JNICALL Java_jp_nekoasuka_studyocr_NekoOcrLine_nativeClose(JNIEnv*e,jclass cls,jlong h){
 (void)e;(void)cls;if(h)neko_v47_close((void*)(uintptr_t)h);
}
JNIEXPORT jbyteArray JNICALL Java_jp_nekoasuka_studyocr_NekoOcrLine_nativeRecognize(JNIEnv*e,jclass cls,jlong h,jbyteArray rgb,jint w,jint height,jint stride,jint workers){
 (void)cls;
 if(!h||!rgb||w<=0||height<=0||w>MAX_DIM||height>MAX_DIM||stride<w*3||workers<1||workers>4){
  error(e,"java/lang/IllegalArgumentException","invalid RGB line or handle");return NULL;
 }
 uint64_t bytes=(uint64_t)(height-1)*(uint64_t)stride+(uint64_t)w*3;
 if(bytes>MAX_RGB||bytes>(uint64_t)(*e)->GetArrayLength(e,rgb)){
  error(e,"java/lang/IllegalArgumentException","RGB buffer bounds");return NULL;
 }
 uint8_t*data=malloc((size_t)bytes);float*x=malloc((size_t)3*HEIGHT*WIDTH*sizeof(float));
 if(!data||!x){free(data);free(x);error(e,"java/lang/OutOfMemoryError","OCR line allocation");return NULL;}
 (*e)->GetByteArrayRegion(e,rgb,0,(jsize)bytes,(jbyte*)data);
 if((*e)->ExceptionCheck(e)){free(data);free(x);return NULL;}
 int active=0,n=neko_v3_prepare_rgb(data,(size_t)bytes,w,height,(size_t)stride,x,(size_t)3*HEIGHT*WIDTH,&active);free(data);
 if(n<=0){free(x);error(e,"java/io/IOException","OCR image preparation failed");return NULL;}
 int ids[MAX_TOKENS],early=0;void*m=(void*)(uintptr_t)h;
 int count=neko_v49_decode(m,x,n,active,ids,MAX_TOKENS,workers,1,INFINITY,.25,.5,0.,0,1,&early);free(x);
 if(count<0||count>MAX_TOKENS||early){error(e,"java/io/IOException","OCR recognition failed");return NULL;}
 // Return standard UTF-8 bytes, not JNI modified UTF-8: supplementary Unicode
 // and punctuation must survive without surrogate or NUL corruption.
 size_t size=0;const char*labels[MAX_TOKENS];
 for(int i=0;i<count;i++){
  labels[i]=neko_v47_label(m,ids[i]);if(!labels[i]){error(e,"java/io/IOException","OCR invalid label");return NULL;}
  size_t k=strlen(labels[i]);if(k>65535||size>INT_MAX-k){error(e,"java/io/IOException","OCR result too long");return NULL;}size+=k;
 }
 jbyteArray out=(*e)->NewByteArray(e,(jsize)size);if(!out)return NULL;
 jsize offset=0;for(int i=0;i<count;i++){
  jsize k=(jsize)strlen(labels[i]);(*e)->SetByteArrayRegion(e,out,offset,k,(const jbyte*)labels[i]);if((*e)->ExceptionCheck(e))return NULL;offset+=k;
 }
 return out;
}
