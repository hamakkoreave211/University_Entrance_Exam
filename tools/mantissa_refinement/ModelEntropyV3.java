// Bit-for-bit FP32 model storage decoder. No external dependency or disk expansion.
import java.io.DataInputStream;
import java.io.IOException;
import java.io.InputStream;

public final class ModelEntropyV3 {
    private ModelEntropyV3() {}
    private static final int MAX_MODEL=64*1024*1024, MAX_BLOCK=1024*1024, MAX_SEGMENTS=4096;
    private static int le(DataInputStream in) throws IOException {return Integer.reverseBytes(in.readInt());}
    public static byte[] decode(InputStream input) throws IOException {
        DataInputStream in=new DataInputStream(input);
        int magic=in.readInt();
        if(magic==0x42504533) return decodeV3(in);
        if(magic!=0x42504532) throw new IOException("Invalid entropy header");
        int size=le(in), block=le(in), count=le(in);
        if(size<=0||size>MAX_MODEL||block<=0||block>MAX_BLOCK||(block&3)!=0||count<0||count>MAX_SEGMENTS)
            throw new IOException("Invalid entropy size");
        int[] offsets=new int[count], ends=new int[count], modes=new int[count];
        int last=0;
        for(int i=0;i<count;i++){
            int a=le(in),n=le(in),mode=le(in);
            if(a<last||a>size||n<=0||(n&3)!=0||n>size-a||mode<1||mode>4)
                throw new IOException("Invalid entropy segment");
            offsets[i]=a;ends[i]=last=a+n;modes[i]=mode;
        }
        byte[] out=new byte[size], buf=new byte[block];
        int pos=0;
        for(int i=0;i<count;i++){
            in.readFully(out,pos,offsets[i]-pos);pos=offsets[i];
            while(pos<ends[i]){
                int n=Math.min(block,ends[i]-pos);
                in.readFully(buf,0,n);
                restoreBlock(buf,out,pos,n,modes[i]);pos+=n;
            }
        }
        in.readFully(out,pos,size-pos);
        if(in.read()!=-1)throw new IOException("Trailing model data");
        return out;
    }
    private static byte[] decodeV3(DataInputStream in)throws IOException {
        int size=le(in), count=le(in);
        if(size<=0||size>MAX_MODEL||count<0||count>MAX_SEGMENTS)throw new IOException("Invalid storage size");
        int[] offsets=new int[count],ends=new int[count],modes=new int[count];
        int last=0;
        for(int i=0;i<count;i++){
            int a=le(in), n=le(in), mode=le(in), stored=le(in);
            if(a<last||a>size||n<=0||(n&3)!=0||n>size-a||mode<0||mode>6||stored!=(mode<=4?n:n/2))
                throw new IOException("Invalid storage segment");
            offsets[i]=a; ends[i]=last=a+n; modes[i]=mode;
        }
        byte[] out=new byte[size], buf=new byte[MAX_BLOCK];
        int pos=0;
        for(int i=0;i<count;i++){
            in.readFully(out,pos,offsets[i]-pos);pos=offsets[i];
            while(pos<ends[i]){
                int n=Math.min(MAX_BLOCK,ends[i]-pos),mode=modes[i];
                int stored=mode<=4?n:n/2;
                in.readFully(buf,0,stored);
                if(mode==0)System.arraycopy(buf,0,out,pos,n);
                else if(mode<=4)restoreBlock(buf,out,pos,n,mode);
                else restoreHalf(buf,out,pos,n,mode);
                pos+=n;
            }
        }
        in.readFully(out,pos,size-pos);
        if(in.read()!=-1)throw new IOException("Trailing model data");
        return out;
    }
    private static int halfToFloatBits(int half)throws IOException {
        int sign=(half&0x8000)<<16, exp=(half>>>10)&31, frac=half&1023;
        if(exp==31)throw new IOException("Nonfinite half storage");
        if(exp==0){
            if(frac==0)return sign;
            int e=-14;
            while((frac&1024)==0){frac<<=1;e--;}
            return sign|((e+127)<<23)|((frac&1023)<<13);
        }
        return sign|((exp+112)<<23)|(frac<<13);
    }
    private static void putBits(byte[] out,int p,int x){
        out[p]=(byte)x;out[p+1]=(byte)(x>>>8);out[p+2]=(byte)(x>>>16);out[p+3]=(byte)(x>>>24);
    }
    private static void restoreHalf(byte[] buf,byte[] out,int pos,int bytes,int mode)throws IOException {
        int n=bytes/4;
        if(mode==5){
            for(int j=0;j<n;j++)putBits(out,pos+4*j,halfToFloatBits((buf[j]&255)|((buf[j+n]&255)<<8)));
        }else if((n&7)==0){
            int plane=n/8;
            for(int group=0;group<plane;group++){
                long low=0, high=0;
                for(int k=0;k<8;k++){
                    low|=(buf[k*plane+group]&255L)<<(8*k);
                    high|=(buf[(8+k)*plane+group]&255L)<<(8*k);
                }
                low=transpose(low);high=transpose(high);
                for(int k=0;k<8;k++){
                    int half=(int)(low>>>(8*k))&255;
                    half|=((int)(high>>>(8*k))&255)<<8;
                    putBits(out,pos+32*group+4*k,halfToFloatBits(half));
                }
            }
        }else{
            for(int j=0;j<n;j++){
                int h=0;
                for(int k=0;k<16;k++){
                    int bit=k*n+j;h|=((buf[bit>>>3]>>>(bit&7))&1)<<k;
                }
                putBits(out,pos+4*j,halfToFloatBits(h));
            }
        }
    }
    private static long transpose(long x) {
        long t=(x^(x>>>7))&0x00AA00AA00AA00AAL;x^=t^(t<<7);
        t=(x^(x>>>14))&0x0000CCCC0000CCCCL;x^=t^(t<<14);
        t=(x^(x>>>28))&0x00000000F0F0F0F0L;return x^t^(t<<28);
    }
    private static void restoreBlock(byte[] buf,byte[] out,int pos,int bytes,int mode){
        int n=bytes/4;
        boolean exp=mode==2||mode==4;
        if(mode<=2){
            for(int j=0;j<n;j++){
                int p=pos+4*j, c=buf[j+2*n]&255,d=buf[j+3*n]&255;
                out[p]=buf[j];out[p+1]=buf[j+n];
                out[p+2]=(byte)(exp?(c&127)|((d&1)<<7):c);
                out[p+3]=(byte)(exp?(d>>>1)|(c&128):d);
            }
        }else if((n&7)==0){
            int plane=n/8;
            for(int byteIndex=0;byteIndex<4;byteIndex++){
                int b=byteIndex*8*plane;
                for(int group=0;group<plane;group++){
                    long x=0;
                    for(int k=0;k<8;k++) x|=(buf[b+k*plane+group]&255L)<<(8*k);
                    x=transpose(x);int p=pos+32*group+byteIndex;
                    for(int k=0;k<8;k++)out[p+k*4]=(byte)(x>>>(8*k));
                }
            }
            if(exp)unrotate(out,pos,bytes);
        }else{
            for(int j=0;j<n;j++){
                int x=0;
                for(int k=0;k<32;k++){
                    int bit=k*n+j;x|=((buf[bit>>>3]>>>(bit&7))&1)<<k;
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
}
