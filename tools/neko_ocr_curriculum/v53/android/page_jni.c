#include <jni.h>
#include <stdint.h>
#include <stddef.h>
extern int neko_v52_bands(const uint8_t*,size_t,int,int,int*,int);
static void fail(JNIEnv*e,const char*msg){jclass c=(*e)->FindClass(e,"java/io/IOException");if(c){(*e)->ThrowNew(e,c,msg);(*e)->DeleteLocalRef(e,c);}}
JNIEXPORT jintArray JNICALL Java_jp_nekoasuka_studyocr_NekoPage_bands(JNIEnv*e,jclass cls,jbyteArray gray,jint w,jint h){
 (void)cls;if(!gray||w<1||h<1||w>2048||h>2048||(*e)->GetArrayLength(e,gray)!=(jint)((size_t)w*h)){fail(e,"Invalid page");return NULL;}
 jbyte*p=(*e)->GetByteArrayElements(e,gray,NULL);if(!p)return NULL;
 int boxes[128*4];int n=neko_v52_bands((uint8_t*)p,(size_t)w*h,w,h,boxes,128);(*e)->ReleaseByteArrayElements(e,gray,p,JNI_ABORT);
 if(n<0){fail(e,"Complex page: select a smaller horizontal region");return NULL;}
 jintArray a=(*e)->NewIntArray(e,n*4);if(a&&n)(*e)->SetIntArrayRegion(e,a,0,n*4,(jint*)boxes);return a;
}
