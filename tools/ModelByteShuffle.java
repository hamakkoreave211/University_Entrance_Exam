package com.paddle.ocr.util;
// Lossless, streaming decoder. Designed for Android Java/Kotlin input streams.
// Does not require native libraries or write unpacked model files to storage.
import java.io.DataInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.util.Arrays;

public final class ModelByteShuffle {
    private static final int MAX_MODEL = 64 * 1024 * 1024;
    private static final int MAX_BLOCK = 1024 * 1024;
    private static final int MAX_SEGMENTS = 4096;
    private ModelByteShuffle() {}
    private static int le32(DataInputStream in) throws IOException {
        return Integer.reverseBytes(in.readInt());
    }
    public static byte[] decode(InputStream source) throws IOException {
        DataInputStream in = new DataInputStream(source);
        if (in.readInt() != 0x42505331) throw new IOException("Invalid model encoding");
        int size=le32(in), block=le32(in), count=le32(in);
        if (size<=0 || size>MAX_MODEL || block<4 || block>MAX_BLOCK || (block&3)!=0 || count<0 || count>MAX_SEGMENTS)
            throw new IOException("Invalid model size");
        int[] offset=new int[count],length=new int[count]; int last=0;
        for(int i=0;i<count;i++){
            int p=le32(in), n=le32(in);
            if(p<last || p>size || n<=0 || (n&3)!=0 || n>size-p) throw new IOException("Invalid model segment");
            offset[i]=p; length[i]=n; last=p+n;
        }
        byte[] output=new byte[size];
        byte[] scratch=new byte[block];
        int cursor=0;
        for(int i=0;i<count;i++){
            in.readFully(output,cursor,offset[i]-cursor);
            cursor=offset[i];
            int end=cursor+length[i];
            while(cursor<end){
                int bytes=Math.min(block,end-cursor), plane=bytes/4;
                in.readFully(scratch,0,bytes);
                int p=cursor;
                for(int j=0;j<plane;j++){
                    output[p++]=scratch[j];output[p++]=scratch[j+plane];
                    output[p++]=scratch[j+2*plane];output[p++]=scratch[j+3*plane];
                }
                cursor+=bytes;
            }
        }
        in.readFully(output,cursor,size-cursor);
        if(in.read()!=-1) throw new IOException("Extra bytes after model");
        return output;
    }
}
