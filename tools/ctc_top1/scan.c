/* Exact CTC top-1 comparator. No fast math, no probability rounding.
 * The tensor remains owned by ORT; read only during the JNI call.
 */
#include <stddef.h>
#include <stdint.h>
#include <limits.h>
#include <string.h>
#ifdef TOP1_HOST_TEST
# define SCAN_VIS __attribute__((visibility("default")))
#else
# define SCAN_VIS static
#endif
SCAN_VIS void scan_rows(const float *data, size_t rows, size_t classes, int32_t *indices, float *probs) {
    for (size_t r = 0; r < rows; ++r) {
        const float *row = data + r * classes;
        size_t max_idx = 0;
        float max_val = row[0];
        // Same strict >, first-index tie, and NaN handling as Kotlin CTCDecoder.
        for (size_t c = 1; c < classes; ++c) {
            if (row[c] > max_val) { max_val = row[c]; max_idx = c; }
        }
        indices[r] = (int32_t)max_idx;
        // Copy selected original bits, preserving signed zero/NaN payload.
        memcpy(probs + r, row + max_idx, sizeof(float));
    }
}
#ifndef TOP1_HOST_TEST
#include <jni.h>
#include "onnxruntime_c_api.h"
static int ok(const OrtApi *api, OrtStatus *status) {
    if (!status) return 1;
    api->ReleaseStatus(status);
    return 0;
}
JNIEXPORT jboolean JNICALL Java_ai_onnxruntime_ExactTop1_scan(
    JNIEnv *env, jclass cls, jlong api_handle, jlong value_handle,
    jint rows, jint classes, jintArray index_out, jfloatArray prob_out) {
    (void)cls;
    const OrtApi *api = (const OrtApi *)(uintptr_t)api_handle;
    OrtValue *value = (OrtValue *)(uintptr_t)value_handle;
    if (!api || !value || rows <= 0 || classes <= 0 || !index_out || !prob_out ||
        (*env)->GetArrayLength(env,index_out) != rows ||
        (*env)->GetArrayLength(env,prob_out) != rows ||
        (size_t)rows > SIZE_MAX / (size_t)classes / sizeof(float)) return JNI_FALSE;
    size_t count = 0, rank = 0;
    int64_t dims[3] = {0,0,0};
    ONNXTensorElementDataType type = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
    OrtTensorTypeAndShapeInfo *shape = NULL;
    if (!ok(api,api->GetTensorTypeAndShape(value,&shape)) || !shape) return JNI_FALSE;
    int valid = ok(api,api->GetTensorElementType(shape,&type)) &&
      type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT &&
      ok(api,api->GetDimensionsCount(shape,&rank)) && rank == 3 &&
      ok(api,api->GetDimensions(shape,dims,3)) && dims[0] > 0 && dims[1] > 0 &&
      dims[0] <= INT_MAX && dims[1] <= INT_MAX &&
      dims[0] * dims[1] == rows && dims[2] == classes &&
      ok(api,api->GetTensorShapeElementCount(shape,&count)) &&
      count == (size_t)rows * (size_t)classes;
    api->ReleaseTensorTypeAndShapeInfo(shape);
    if (!valid) return JNI_FALSE;
    const OrtMemoryInfo *memory = NULL;
    const char *name = NULL;
    if (!ok(api,api->GetTensorMemoryInfo(value,&memory)) || !memory ||
        !ok(api,api->MemoryInfoGetName(memory,&name)) || !name || strcmp(name,"Cpu") != 0)
        return JNI_FALSE;
    void *data = NULL;
    if (!ok(api,api->GetTensorMutableData(value,&data)) || !data) return JNI_FALSE;
    jint *indices = (*env)->GetIntArrayElements(env,index_out,NULL);
    if (!indices) return JNI_FALSE;
    jfloat *probs = (*env)->GetFloatArrayElements(env,prob_out,NULL);
    if (!probs) { (*env)->ReleaseIntArrayElements(env,index_out,indices,JNI_ABORT); return JNI_FALSE; }
    scan_rows((const float *)data,(size_t)rows,(size_t)classes,(int32_t *)indices,probs);
    (*env)->ReleaseFloatArrayElements(env,prob_out,probs,0);
    (*env)->ReleaseIntArrayElements(env,index_out,indices,0);
    return JNI_TRUE;
}
#endif
