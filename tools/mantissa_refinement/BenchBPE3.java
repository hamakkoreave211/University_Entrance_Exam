import java.io.*;
import java.util.*;
import java.util.zip.*;
import java.nio.file.*;
import java.security.*;
public final class BenchBPE3 {
    public static void main(String[] args)throws Exception{
        try(ZipFile z=new ZipFile(args[0])){
            for(String kind:new String[]{"det","rec"}){
                byte[] raw=z.getInputStream(z.getEntry(kind+".ort")).readAllBytes();
                for(String form:new String[]{"bpe2","bpe3"}){
                    long[] times=new long[13];
                    for(int i=0;i<times.length;i++){
                        long start=System.nanoTime();
                        byte[] data;
                        try(InputStream in=z.getInputStream(z.getEntry(kind+"."+form))){
                            data=ModelEntropyV3.decode(in);
                        }
                        times[i]=System.nanoTime()-start;
                        if(!Arrays.equals(raw,data))throw new AssertionError(kind+" "+form);
                    }
                    Arrays.sort(times,3,times.length);
                    System.out.printf(Locale.ROOT,"%s %s bytes=%d median_ms=%.3f sha=%s%n",kind,form,z.getEntry(kind+"."+form).getCompressedSize(),times[8]/1e6,HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest(raw)));
                }
            }
            for(String kind:new String[]{"det","rec"}){
                byte[] valid=z.getInputStream(z.getEntry(kind+".bpe3")).readAllBytes();
                for(int length:new int[]{0,3,12,24,valid.length-1}){
                    try{ModelEntropyV3.decode(new ByteArrayInputStream(Arrays.copyOf(valid,length)));throw new AssertionError("Truncated accepted");}
                    catch(IOException expected){}
                }
                byte[] extra=Arrays.copyOf(valid,valid.length+1);
                try{ModelEntropyV3.decode(new ByteArrayInputStream(extra));throw new AssertionError("Trailing accepted");}
                catch(IOException expected){}
            }
        }
        System.out.println("PASS: full model bytes and malformed inputs");
    }
}
