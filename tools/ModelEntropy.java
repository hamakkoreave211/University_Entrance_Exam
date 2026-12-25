package com.paddle.ocr.util;
// Bit-for-bit FP32 model storage decoder. No external dependency or disk expansion.
import java.io.DataInputStream;
import java.io.IOException;
import java.io.InputStream;

public final class ModelEntropy {
    private ModelEntropy() {}
    private static final int MAX_MODEL=64*1024*1024, MAX_BLOCK=1024*1024, MAX_SEGMENTS=4096;
    private static int le(DataInputStream in) throws IOException {return Integer.reverseBytes(in.readInt());}
    public static byte[] decode(InputStream input) throws IOException {
        DataInputStream in=new DataInputStream(input);
        int magic=in.readInt();
        if(magic==0x42505336)return decodeSparse(in);
        boolean grouped=magic==0x42504534;
        if(!grouped && magic!=0x42504532) throw new IOException("Invalid entropy header");
        int size=le(in), block=le(in), count=le(in);
        if(size<=0||size>MAX_MODEL||block<=0||block>MAX_BLOCK||(block&3)!=0||count<0||count>MAX_SEGMENTS)
            throw new IOException("Invalid entropy size");
        int[] offsets=new int[count], ends=new int[count], modes=new int[count];
        int last=0;
        for(int i=0;i<count;i++){
            int a=le(in),n=le(in),mode=le(in);
            if(a<last||a>size||n<=0||(n&3)!=0||n>size-a||mode<1||mode>(grouped?5:4))
                throw new IOException("Invalid entropy segment");
            offsets[i]=a;ends[i]=last=a+n;modes[i]=mode;
        }
        byte[] out=new byte[size], buf=new byte[block];
        int[] cursor=grouped?new int[256]:null;
        int pos=0;
        for(int i=0;i<count;i++){
            in.readFully(out,pos,offsets[i]-pos);pos=offsets[i];
            while(pos<ends[i]){
                int n=Math.min(block,ends[i]-pos);
                in.readFully(buf,0,n);
                if(modes[i]==5)restoreGrouped(buf,0,out,pos,n,cursor);
                else restoreBlock(buf,0,out,pos,n,modes[i]);
                pos+=n;
            }
        }
        in.readFully(out,pos,size-pos);
        if(in.read()!=-1)throw new IOException("Trailing model data");
        return out;
    }
    private static long transpose(long x) {
        long t=(x^(x>>>7))&0x00AA00AA00AA00AAL;x^=t^(t<<7);
        t=(x^(x>>>14))&0x0000CCCC0000CCCCL;x^=t^(t<<14);
        t=(x^(x>>>28))&0x00000000F0F0F0F0L;return x^t^(t<<28);
    }
    private static void restoreBlock(byte[] buf,int offset,byte[] out,int pos,int bytes,int mode){
        if(mode==0){System.arraycopy(buf,offset,out,pos,bytes);return;}
        int n=bytes/4;
        boolean exp=mode==2||mode==4;
        if(mode<=2){
            for(int j=0;j<n;j++){
                int p=pos+4*j, c=buf[offset+j+2*n]&255,d=buf[offset+j+3*n]&255;
                out[p]=buf[offset+j];out[p+1]=buf[offset+j+n];
                out[p+2]=(byte)(exp?(c&127)|((d&1)<<7):c);
                out[p+3]=(byte)(exp?(d>>>1)|(c&128):d);
            }
        }else if((n&7)==0){
            int plane=n/8;
            for(int byteIndex=0;byteIndex<4;byteIndex++){
                int b=byteIndex*8*plane;
                for(int group=0;group<plane;group++){
                    long x=0;
                    for(int k=0;k<8;k++) x|=(buf[offset+b+k*plane+group]&255L)<<(8*k);
                    x=transpose(x);int p=pos+32*group+byteIndex;
                    for(int k=0;k<8;k++)out[p+k*4]=(byte)(x>>>(8*k));
                }
            }
            if(exp)unrotate(out,pos,bytes);
        }else{
            for(int j=0;j<n;j++){
                int x=0;
                for(int k=0;k<32;k++){
                    int bit=k*n+j;x|=((buf[offset+(bit>>>3)]>>>(bit&7))&1)<<k;
                }
                int p=pos+4*j;
                out[p]=(byte)x;out[p+1]=(byte)(x>>>8);
                out[p+2]=(byte)(x>>>16);out[p+3]=(byte)(x>>>24);
            }
            if(exp)unrotate(out,pos,bytes);
        }
    }
    private static void unrotate(byte[] out,int pos,int bytes){
        for(int p=pos+2;p<pos+bytes;p+=4){
            int c=out[p]&255,d=out[p+1]&255;
            out[p]=(byte)((c&127)|((d&1)<<7));out[p+1]=(byte)((d>>>1)|(c&128));
        }
    }
    private static void restoreGrouped(byte[] buf,int offset,byte[] out,int pos,int bytes,int[] cursor){
        int n=bytes/4;
        java.util.Arrays.fill(cursor,0);
        for(int j=0;j<n;j++)cursor[buf[offset+j]&255]++;
        int sum=0;
        for(int j=0;j<256;j++){int count=cursor[j];cursor[j]=sum;sum+=count;}
        for(int j=0;j<n;j++){
            int exponent=buf[offset+j]&255,ix=cursor[exponent]++,p=pos+4*j,c=buf[offset+3*n+ix]&255;
            out[p]=buf[offset+n+ix];out[p+1]=buf[offset+2*n+ix];
            out[p+2]=(byte)((c&127)|((exponent&1)<<7));
            out[p+3]=(byte)((exponent>>>1)|(c&128));
        }
    }

    // BPS6 variable-length chunks; bounded extra input buffer, no compact output
    // arrays. All selected FP32 values are restored as original 32-bit patterns.
    private static final int DICTIONARY=21;
    private static final int MAX_STORED=MAX_BLOCK+MAX_BLOCK/32+1032;
    private static int readLE(byte[] a,int p){
        return (a[p]&255)|((a[p+1]&255)<<8)|((a[p+2]&255)<<16)|((a[p+3]&255)<<24);
    }
    private static byte[] decodeSparse(DataInputStream in) throws IOException{
        int size=le(in),count=le(in);
        if(size<=0||size>MAX_MODEL||count<0||count>MAX_SEGMENTS)throw new IOException("Invalid sparse header");
        int[] offsets=new int[count],lengths=new int[count],modes=new int[count],stored=new int[count];
        int last=0;
        for(int i=0;i<count;i++){
            int o=le(in),n=le(in),m=le(in),c=le(in);
            if(o<last||o>size||n<=0||n>MAX_BLOCK||(n&3)!=0||n>size-o||
                !((m>=1&&m<=5)||(m>=8&&m<=13)||m==DICTIONARY)||
                c<=0||c>n+(n/4+7)/8+1032)throw new IOException("Invalid sparse segment");
            offsets[i]=o;lengths[i]=n;modes[i]=m;stored[i]=c;last=o+n;
        }
        byte[] out=new byte[size],buf=new byte[MAX_STORED];int[] cursor=new int[256];
        int pos=0;
        for(int i=0;i<count;i++){
            int o=offsets[i],n=lengths[i],m=modes[i],c=stored[i];
            in.readFully(out,pos,o-pos);in.readFully(buf,0,c);
            if(m<=5){
                if(c!=n)throw new IOException("Plain block length");
                if(m==5)restoreGrouped(buf,0,out,o,n,cursor);
                else restoreBlock(buf,0,out,o,n,m);
            }else restoreCompact(buf,c,out,o,n,m,cursor);
            pos=o+n;
        }
        in.readFully(out,pos,size-pos);
        if(in.read()!=-1)throw new IOException("Trailing sparse data");
        return out;
    }
    private static void groupedWord(byte[] buf,int data,int count,int q,byte[] out,int dest,int[] cursor){
        int exp=buf[data+q]&255,ix=cursor[exp]++,c=buf[data+3*count+ix]&255;
        out[dest]=buf[data+count+ix];out[dest+1]=buf[data+2*count+ix];
        out[dest+2]=(byte)((c&127)|((exp&1)<<7));out[dest+3]=(byte)((exp>>>1)|(c&128));
    }
    private static void restoreCompact(byte[] buf,int len,byte[] out,int pos,int bytes,int mode,int[] cursor) throws IOException{
        int words=bytes/4,ml=(words+7)/8,k=0,hitCount=0,mask=0,code=0;
        boolean dict=mode==DICTIONARY;
        if(dict){
            if(len<8)throw new IOException("Dictionary header");
            k=readLE(buf,0);hitCount=readLE(buf,4);
            if(k<1||k>256||hitCount<0||hitCount>words)throw new IOException("Dictionary range");
            mask=8+4*k;
        }
        if(mask+ml>len)throw new IOException("Mask truncated");
        if((words&7)!=0&&((buf[mask+ml-1]&255) >>> (words&7))!=0)throw new IOException("Mask padding");
        int bits=0;
        for(int i=0;i<ml;i++)bits+=Integer.bitCount(buf[mask+i]&255);
        if(dict&&bits!=hitCount)throw new IOException("Dictionary count");
        code=mask+ml;
        int compactWords=dict?words-bits:bits;
        int data=code+(dict?hitCount:0);
        if(data>len||len-data!=4*compactWords)throw new IOException("Compact length");
        int base=dict?5:mode-8,tail=pos+4*(words-compactWords);
        // The common grouped transform writes directly to final word positions.
        // Other transforms decode into the tail of the final block and move
        // forward: destination never crosses the next unread compact word.
        int q=0;
        if(base==5){
            java.util.Arrays.fill(cursor,0);
            for(int j=0;j<compactWords;j++)cursor[buf[data+j]&255]++;
            int sum=0;
            for(int j=0;j<256;j++){int c=cursor[j];cursor[j]=sum;sum+=c;}
            if(!dict){
                // Output is fresh here. Skip complete zero runs and emit
                // only set-mask words, avoiding stores of four zero bytes.
                for(int b=0;b<ml;b++){
                    int set=buf[mask+b]&255;
                    while(set!=0){
                        int j=b*8+Integer.numberOfTrailingZeros(set);
                        groupedWord(buf,data,compactWords,q++,out,pos+4*j,cursor);
                        set&=set-1;
                    }
                }
            }else{
                // Zero mask chunks are ordinary contiguous non-dictionary words.
                // Use a single bit extraction per run, not per float.
                for(int b=0;b<ml;b++){
                    int set=buf[mask+b]&255,j=b*8,end=Math.min(j+8,words);
                    while(set!=0){
                        int hit=b*8+Integer.numberOfTrailingZeros(set);
                        for(;j<hit;j++)groupedWord(buf,data,compactWords,q++,out,pos+4*j,cursor);
                        int idx=buf[code++]&255;
                        if(idx>=k)throw new IOException("Dictionary code");
                        int dest=pos+4*j++,from=8+4*idx;
                        out[dest]=buf[from];out[dest+1]=buf[from+1];out[dest+2]=buf[from+2];out[dest+3]=buf[from+3];
                        set&=set-1;
                    }
                    for(;j<end;j++)groupedWord(buf,data,compactWords,q++,out,pos+4*j,cursor);
                }
            }
        }else{
            restoreBlock(buf,data,out,tail,4*compactWords,base);
            // Sparse bits: move contiguous runs from the in-place compact tail
            // while writing zero runs. Destination never exceeds source.
            for(int b=0;b<ml;b++){
                int set=buf[mask+b]&255,j=b*8,end=Math.min(j+8,words);
                if(set==255){
                    System.arraycopy(out,tail+4*q,out,pos+4*j,32);q+=8;continue;
                }
                while(set!=0){
                    int hit=b*8+Integer.numberOfTrailingZeros(set);
                    java.util.Arrays.fill(out,pos+4*j,pos+4*hit,(byte)0);
                    int dest=pos+4*hit,from=tail+4*q++;
                    out[dest]=out[from];out[dest+1]=out[from+1];out[dest+2]=out[from+2];out[dest+3]=out[from+3];
                    j=hit+1;set&=set-1;
                }
                java.util.Arrays.fill(out,pos+4*j,pos+4*end,(byte)0);
            }
        }
        if(q!=compactWords)throw new IOException("Compact count");
    }
}
