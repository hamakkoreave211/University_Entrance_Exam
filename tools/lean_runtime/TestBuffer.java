import java.nio.*;
import java.util.*;
public class TestBuffer {
 static float[] old(FloatBuffer b) {
  FloatBuffer d=b.duplicate(); d.rewind();
  float[] a=new float[d.remaining()];d.get(a);return a;
 }
 static float[] lean(FloatBuffer b) {
  FloatBuffer d=b.duplicate();d.rewind();
  if(d.hasArray()&&d.arrayOffset()==0&&d.remaining()==d.array().length)return d.array();
  float[] a=new float[d.remaining()];d.get(a);return a;
 }
 static void test(FloatBuffer b) {
  float[] x=old(b),y=lean(b);if(x.length!=y.length)throw new Error();
  for(int i=0;i<x.length;i++)if(Float.floatToRawIntBits(x[i])!=Float.floatToRawIntBits(y[i]))throw new Error("bits "+i);
 }
 public static void main(String[] args){
  Random r=new Random(3315);int n=128*18710;float[] a=new float[n];
  for(int i=0;i<n;i++)a[i]=Float.intBitsToFloat(r.nextInt());
  FloatBuffer b=FloatBuffer.wrap(a);
  test(b); if(lean(b)!=a)throw new Error("extra copy");
  b.position(4);test(b);test(b.slice());test(b.asReadOnlyBuffer());b.limit(n-2);test(b);
  FloatBuffer direct=ByteBuffer.allocateDirect(4096).order(ByteOrder.nativeOrder()).asFloatBuffer();
  direct.put(a,0,direct.capacity());direct.flip();test(direct);
  test(FloatBuffer.allocate(0));test(FloatBuffer.wrap(new float[]{0,-0f,Float.NaN,Float.POSITIVE_INFINITY,Float.NEGATIVE_INFINITY}));
  long[] t=new long[30];for(int i=0;i<t.length;i++){long s=System.nanoTime();float[] x=old(FloatBuffer.wrap(a));if(x[0]!=a[0]&& !Float.isNaN(a[0]))throw new Error();t[i]=System.nanoTime()-s;}
  Arrays.sort(t);System.out.printf("PASS: %d FP32 values, 8 heap/direct/slice/read-only/limit/empty/special cases, avoid second %d-byte array; old copy median %.3f ms (host)%n",n,n*4,t[15]/1e6);
 }
}
