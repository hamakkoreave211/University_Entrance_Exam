package jp.nekoasuka.studyocr;
import android.app.Activity;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.util.Base64;
import android.webkit.WebView;
import androidx.webkit.JavaScriptReplyProxy;
import androidx.webkit.WebViewCompat;
import androidx.webkit.WebViewFeature;
import androidx.webkit.WebMessageCompat;
import org.json.JSONArray;
import org.json.JSONObject;
import java.io.*;
import java.util.Collections;
import java.util.concurrent.*;
import java.util.concurrent.atomic.AtomicBoolean;
import java.security.MessageDigest;

/** Development-only offline OCR bridge. No external recognition or automatic grade writes. */
public final class StudyOcrBridge {
    private static final String ORIGIN="https://appassets.androidplatform.net";
    private static final int MAX_BYTES=16*1024*1024, MAX_PIXELS=12_000_000;
    private final Activity activity;
    private final ExecutorService io=Executors.newSingleThreadExecutor();
    private final AtomicBoolean busy=new AtomicBoolean();
    private volatile boolean closed;
    private NekoOcrLine engine;
    public StudyOcrBridge(Activity activity,WebView web){
        this.activity=activity;
        if(WebViewFeature.isFeatureSupported(WebViewFeature.WEB_MESSAGE_LISTENER))
            WebViewCompat.addWebMessageListener(web,"StudyOcrPort",Collections.singleton(ORIGIN),(w,m,origin,main,reply)->{
                if(main&&!closed&&(ORIGIN.equals(origin.toString())|| (ORIGIN+"/").equals(origin.toString()))&&m.getType()==WebMessageCompat.TYPE_STRING) receive(m.getData(),reply);
            });
    }
    private void reply(JavaScriptReplyProxy proxy,String id,JSONObject value,String error){
        activity.runOnUiThread(()->{
            if(closed||activity.isDestroyed())return;
            try {JSONObject result=new JSONObject().put("id",id).put("ok",error==null);
                if(error==null)result.put("value",value);else result.put("error",error);
                proxy.postMessage(result.toString());
            }catch(Exception ignored){}
        });
    }
    private void receive(String raw,JavaScriptReplyProxy proxy){
        if(raw==null||raw.length()>MAX_BYTES*4L/3+4096)return;
        JSONObject req;try{req=new JSONObject(raw);}catch(Exception e){return;}
        final String id=req.optString("id");
        if(id.isEmpty()||id.length()>40||!"recognize".equals(req.optString("op")))return;
        if(!busy.compareAndSet(false,true)){reply(proxy,id,null,"別の画像を認識中です。");return;}
        try{io.execute(()->{
            Bitmap bitmap=null;
            try{
                long start=System.nanoTime();String encoded=req.getString("data");
                if(encoded.length()>MAX_BYTES*4L/3+8)throw new IOException();
                byte[] bytes=Base64.decode(encoded,Base64.DEFAULT);
                if(bytes.length<1||bytes.length>MAX_BYTES)throw new IOException();
                BitmapFactory.Options bound=new BitmapFactory.Options();bound.inJustDecodeBounds=true;
                BitmapFactory.decodeByteArray(bytes,0,bytes.length,bound);
                if(bound.outWidth<1||bound.outHeight<1||bound.outWidth>6000||bound.outHeight>6000||(long)bound.outWidth*bound.outHeight>MAX_PIXELS)throw new IOException();
                BitmapFactory.Options options=new BitmapFactory.Options();options.inPreferredConfig=Bitmap.Config.ARGB_8888;
                bitmap=BitmapFactory.decodeByteArray(bytes,0,bytes.length,options);if(bitmap==null)throw new IOException();
                if(closed)return;
                int[] boxes=NekoPage.regions(bitmap);
                JSONArray lines=new JSONArray();StringBuilder text=new StringBuilder();
                if(boxes.length!=0&&engine==null)engine=new NekoOcrLine(asset("visual.nkj4",493871,"8aeb98597c4bb3236f51ecd317a6f31100f07080920df1c5d88691f030a7909b"),
                    asset("head.nkp6",765217,"c4193c6daf7923daa6225d76ce19ae7bcf18593184055a9288f15642e2028a9b"),
                    asset("glyph.nkg2",30599,"7857d856794f1bc85d7b8a5d19b64f3fa1c9c5602f4b572fa17f0a3ad6979a02"));
                int workers=Math.max(1,Math.min(4,Runtime.getRuntime().availableProcessors()));
                for(int i=0;i<boxes.length;i+=4){
                    if(closed)return;
                    String line=NekoPage.read(engine,bitmap,boxes,i,workers).trim();
                    if(text.length()!=0)text.append('\n');text.append(line);
                    lines.put(new JSONObject().put("text",line).put("confidence",0).put("confidenceCalibrated",false)
                      .put("bbox",new JSONObject().put("x0",boxes[i]).put("y0",boxes[i+1]).put("x1",boxes[i+2]).put("y1",boxes[i+3])));
                }
                JSONObject response=new JSONObject().put("engine","NekoOCR V53").put("text",text.toString()).put("lines",lines)
                    .put("confidence",0).put("confidenceCalibrated",false).put("reviewRequired",true)
                    .put("elapsedMs",(System.nanoTime()-start)/1_000_000);
                reply(proxy,id,response,null);
            }catch(IOException|IllegalArgumentException e){reply(proxy,id,null,"画像の範囲・形式を確認してください。複雑な紙面は範囲を選択して再認識してください。");}
             catch(Throwable e){reply(proxy,id,null,"ネコ飛鳥専用OCRの認識に失敗しました。再試行または手入力してください。");}
             finally{if(bitmap!=null)bitmap.recycle();busy.set(false);}
        });}catch(RejectedExecutionException e){busy.set(false);}
    }
    private String asset(String name,int size,String expected)throws Exception{
        File dir=new File(activity.getFilesDir(),"neko-v53");if(!dir.isDirectory()&&!dir.mkdirs())throw new IOException();
        File dest=new File(dir,name);if(dest.isFile()&&dest.length()==size&&digest(dest).equals(expected))return dest.getAbsolutePath();
        File tmp=new File(dir,name+".tmp");
        try{
            try(InputStream in=activity.getAssets().open("neko/"+name);OutputStream out=new FileOutputStream(tmp)){
                byte[] buf=new byte[16384];int n,total=0;while((n=in.read(buf))!=-1){total+=n;if(total>size)throw new IOException();out.write(buf,0,n);}if(total!=size)throw new IOException();
            }
            if(!digest(tmp).equals(expected)||!tmp.renameTo(dest))throw new IOException();
        }finally{if(tmp.exists())tmp.delete();}
        return dest.getAbsolutePath();
    }
    private static String digest(File f)throws Exception{
        MessageDigest md=MessageDigest.getInstance("SHA-256");try(InputStream in=new FileInputStream(f)){byte[] b=new byte[16384];int n;while((n=in.read(b))!=-1)md.update(b,0,n);}
        StringBuilder s=new StringBuilder(64);for(byte v:md.digest())s.append(String.format(java.util.Locale.ROOT,"%02x",v&255));return s.toString();
    }
    public void close(){
        closed=true;try{io.execute(()->{if(engine!=null){engine.close();engine=null;}});}catch(RejectedExecutionException ignored){}io.shutdown();
    }
}
