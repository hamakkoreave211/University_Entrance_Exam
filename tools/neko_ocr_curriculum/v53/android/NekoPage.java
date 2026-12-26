package jp.nekoasuka.studyocr;
import java.io.IOException;
import android.graphics.Bitmap;

/** Development-only page-to-line adapter. All coordinates stay within the image. */
final class NekoPage {
    static { System.loadLibrary("nekoocr"); }
    private static native int[] bands(byte[] gray,int w,int h) throws IOException;
    static int[] regions(Bitmap image) throws IOException {
        final int w=image.getWidth(),h=image.getHeight();
        final double scale=Math.min(1.,1600./Math.max(w,h));
        final int aw=Math.max(1,(int)Math.round(w*scale)),ah=Math.max(1,(int)Math.round(h*scale));
        Bitmap small=aw==w&&ah==h?image:Bitmap.createScaledBitmap(image,aw,ah,true);
        byte[] gray=new byte[aw*ah];int[] row=new int[aw];
        try {
            for(int y=0;y<ah;y++){
                small.getPixels(row,0,aw,0,y,aw,1);
                for(int x=0;x<aw;x++){
                    int p=row[x],a=p>>>24;
                    int g=(77*((p>>>16)&255)+150*((p>>>8)&255)+29*(p&255)+128)>>8;
                    gray[y*aw+x]=(byte)((g*a+255*(255-a)+127)/255);
                }
            }
        } finally {if(small!=image)small.recycle();}
        int[] box=bands(gray,aw,ah);
        for(int i=0;i<box.length;i+=4){
            box[i]=(int)((long)box[i]*w/aw);box[i+1]=(int)((long)box[i+1]*h/ah);
            box[i+2]=(int)(((long)box[i+2]*w+aw-1)/aw);
            box[i+3]=(int)(((long)box[i+3]*h+ah-1)/ah);
            if(box[i]<0||box[i+1]<0||box[i+2]>w||box[i+3]>h||box[i+2]<=box[i]||box[i+3]<=box[i+1])
                throw new IOException("Invalid region");
        }
        return box;
    }
    static String read(NekoOcrLine engine,Bitmap image,int[] b,int i,int workers) throws IOException {
        int w=b[i+2]-b[i],h=b[i+3]-b[i+1];
        if((long)w*h*3>64L*1024*1024)throw new IOException("Line too large");
        byte[] rgb=new byte[w*h*3];int[] row=new int[w];int k=0;
        for(int y=b[i+1];y<b[i+3];y++){
            image.getPixels(row,0,w,b[i],y,w,1);
            for(int p:row){
                int a=p>>>24;
                rgb[k++]=(byte)((((p>>>16)&255)*a+255*(255-a)+127)/255);
                rgb[k++]=(byte)((((p>>>8)&255)*a+255*(255-a)+127)/255);
                rgb[k++]=(byte)(((p&255)*a+255*(255-a)+127)/255);
            }
        }
        return engine.recognizeRgb(rgb,w,h,w*3,workers,b.length>4);
    }
}
