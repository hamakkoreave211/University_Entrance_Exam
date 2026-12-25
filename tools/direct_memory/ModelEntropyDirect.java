package com.paddle.ocr.util;

import java.io.DataInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;

/** Bit-exact ORT stream decoder: bounded scratch, no whole-model Java byte array. */
public final class ModelEntropyDirect {
    private static final int MAX_MODEL=64*1024*1024,MAX_BLOCK=1024*1024,MAX_SEGMENTS=4096;
    private ModelEntropyDirect(){}
    private static int le(DataInputStream in)throws IOException{return Integer.reverseBytes(in.readInt());}
    public static ByteBuffer decode(InputStream input)throws IOException{
        DataInputStream in=new DataInputStream(input);
        int magic=in.readInt();boolean grouped=magic==0x42504534;
        if(magic!=0x42504532&&!grouped)throw new IOException("Invalid entropy header");
        int size=le(in),block=le(in),count=le(in);
        if(size<=0||size>MAX_MODEL||block<=0||block>MAX_BLOCK||(block&3)!=0||count<0||count>MAX_SEGMENTS)
            throw new IOException("Invalid entropy bounds");
        int[] offsets=new int[count],ends=new int[count],modes=new int[count];
        int last=0;
        for(int i=0;i<count;i++){
            int off=le(in),n=le(in),mode=le(in);
            if(off<last||off>size||n<=0||(n&3)!=0||n>size-off||mode<1||mode>(grouped?5:4))
                throw new IOException("Invalid entropy segment");
            offsets[i]=off;ends[i]=last=off+n;modes[i]=mode;
        }
        ByteBuffer out=ByteBuffer.allocateDirect(size).order(ByteOrder.LITTLE_ENDIAN);
        byte[] encoded=new byte[block],decoded=new byte[block];
        int[] cursor=grouped?new int[256]:null;
        int pos=0;
        for(int i=0;i<count;i++){
            copy(in,out,encoded,offsets[i]-pos);pos=offsets[i];
            while(pos<ends[i]){
                int n=Math.min(block,ends[i]-pos);
                in.readFully(encoded,0,n);
                if(modes[i]==5)restoreGrouped(encoded,decoded,n,cursor);
                else restoreBlock(encoded,decoded,n,modes[i]);
                out.put(decoded,0,n);pos+=n;
            }
        }
        copy(in,out,encoded,size-pos);
        if(in.read()!=-1||out.position()!=size)throw new IOException("Invalid model length");
        out.flip();
        return out.asReadOnlyBuffer().order(ByteOrder.LITTLE_ENDIAN);
    }
    private static void copy(DataInputStream in,ByteBuffer out,byte[] buf,int remaining)throws IOException{
        while(remaining>0){int n=Math.min(buf.length,remaining);in.readFully(buf,0,n);out.put(buf,0,n);remaining-=n;}
    }
    private static long transpose(long x){
        long t=(x^(x>>>7))&0x00AA00AA00AA00AAL;x^=t^(t<<7);
        t=(x^(x>>>14))&0x0000CCCC0000CCCCL;x^=t^(t<<14);
        t=(x^(x>>>28))&0x00000000F0F0F0F0L;return x^t^(t<<28);
    }
    private static void restoreBlock(byte[] buf,byte[] out,int bytes,int mode){
        int n=bytes/4;boolean exp=mode==2||mode==4;
        if(mode<=2){
            for(int j=0;j<n;j++){
                int p=4*j,c=buf[j+2*n]&255,d=buf[j+3*n]&255;
                out[p]=buf[j];out[p+1]=buf[j+n];out[p+2]=(byte)(exp?(c&127)|((d&1)<<7):c);
                out[p+3]=(byte)(exp?(d>>>1)|(c&128):d);
            }
        }else if((n&7)==0){
            int plane=n/8;
            for(int b=0;b<4;b++)for(int group=0;group<plane;group++){
                long x=0;int at=b*8*plane+group;
                for(int k=0;k<8;k++)x|=(buf[at+k*plane]&255L)<<(8*k);
                x=transpose(x);int p=32*group+b;
                for(int k=0;k<8;k++)out[p+k*4]=(byte)(x>>>(8*k));
            }
            if(exp)unrotate(out,bytes);
        }else{
            for(int j=0;j<n;j++){
                int x=0;for(int k=0;k<32;k++){int bit=k*n+j;x|=((buf[bit>>>3]>>>(bit&7))&1)<<k;}
                int p=4*j;out[p]=(byte)x;out[p+1]=(byte)(x>>>8);out[p+2]=(byte)(x>>>16);out[p+3]=(byte)(x>>>24);
            }
            if(exp)unrotate(out,bytes);
        }
    }
    private static void unrotate(byte[] out,int bytes){
        for(int p=2;p<bytes;p+=4){int c=out[p]&255,d=out[p+1]&255;out[p]=(byte)((c&127)|((d&1)<<7));out[p+1]=(byte)((d>>>1)|(c&128));}
    }
    private static void restoreGrouped(byte[] buf,byte[] out,int bytes,int[] cursor){
        int n=bytes/4;java.util.Arrays.fill(cursor,0);
        for(int j=0;j<n;j++)cursor[buf[j]&255]++;
        int sum=0;for(int j=0;j<256;j++){int count=cursor[j];cursor[j]=sum;sum+=count;}
        for(int j=0;j<n;j++){
            int e=buf[j]&255,ix=cursor[e]++,p=4*j,c=buf[3*n+ix]&255;
            out[p]=buf[n+ix];out[p+1]=buf[2*n+ix];
            out[p+2]=(byte)((c&127)|((e&1)<<7));out[p+3]=(byte)((e>>>1)|(c&128));
        }
    }
}
