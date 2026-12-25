package ai.onnxruntime;

import java.nio.FloatBuffer;
import java.util.concurrent.atomic.AtomicLong;

/** Only used with the pinned ORT Java 1.21.1 and CPU inference.
 *  The native value never escapes the synchronized tensor lifetime.
 */
public final class ExactTop1 {
    private static final boolean NATIVE = load();
    private static final AtomicLong NATIVE_RUNS = new AtomicLong();
    private static boolean load() {
        try { System.loadLibrary("neko_ctc"); return true; }
        catch (LinkageError | SecurityException unused) { return false; }
    }
    private static native boolean scan(long api, long tensor, int rows, int classes,
                                       int[] indices, float[] probabilities);
    public static long getNativeRuns() { return NATIVE_RUNS.get(); }
    public static final class Result {
        public final int batchSize, timeSteps, numClasses;
        public final int[] indices;
        public final float[] probabilities;
        Result(int b,int t,int c) {
            batchSize=b; timeSteps=t; numClasses=c;
            int rows=Math.multiplyExact(b,t);
            indices=new int[rows]; probabilities=new float[rows];
        }
    }
    private ExactTop1() {}
    public static Result extract(OnnxTensor tensor) {
        synchronized (tensor) {
            if (tensor.isClosed()) throw new IllegalStateException("Closed tensor");
            TensorInfo info=tensor.getInfo();
            long[] shape=info.getShape();
            if (info.type!=OnnxJavaType.FLOAT || shape.length!=3 ||
                shape[0]<=0 || shape[1]<=0 || shape[2]<=0)
                throw new IllegalArgumentException("Expected FP32 CTC tensor");
            Result r=new Result(Math.toIntExact(shape[0]),Math.toIntExact(shape[1]),Math.toIntExact(shape[2]));
            int count=Math.multiplyExact(r.indices.length,r.numClasses);
            if (NATIVE) {
                try {
                    if (scan(OnnxRuntime.ortApiHandle,tensor.getNativeHandle(),r.indices.length,r.numClasses,r.indices,r.probabilities)) {
                        NATIVE_RUNS.incrementAndGet(); return r;
                    }
                } catch (LinkageError unused) { /* exact Java fallback below */ }
            }
            FloatBuffer data=tensor.getFloatBuffer();
            if (data==null || data.remaining()!=count)
                throw new IllegalStateException("Unexpected tensor buffer");
            for(int i=0;i<r.indices.length;i++) {
                int offset=i*r.numClasses, maxIndex=0;
                float maxValue=data.get(offset);
                for(int c=1;c<r.numClasses;c++) {
                    float v=data.get(offset+c);
                    if(v>maxValue) {maxValue=v;maxIndex=c;}
                }
                r.indices[i]=maxIndex;r.probabilities[i]=maxValue;
            }
            return r;
        }
    }
}
