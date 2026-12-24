package jp.nekoasuka.universityexam;

import android.Manifest;
import android.app.Activity;
import android.app.AlertDialog;
import android.content.ClipData;
import android.content.ClipboardManager;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.net.Uri;
import android.os.Bundle;
import android.util.Base64;
import android.webkit.*;
import android.widget.Toast;
import androidx.core.content.FileProvider;
import androidx.webkit.JavaScriptReplyProxy;
import androidx.webkit.WebViewAssetLoader;
import androidx.webkit.WebViewCompat;
import androidx.webkit.WebViewFeature;
import org.json.JSONObject;
import java.io.*;
import java.util.*;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

public class MainActivity extends Activity {
    private static final String ORIGIN = "https://appassets.androidplatform.net";
    private static final String HOME = ORIGIN + "/assets/index.html";
    private static final int OPEN = 100, SAVE = 101, CAMERA = 102;
    private static final int LIMIT = 32 * 1024 * 1024;
    private WebView view;
    private ValueCallback<Uri[]> fileCallback;
    private PermissionRequest cameraRequest;
    private Export export;
    private final ExecutorService io = Executors.newSingleThreadExecutor();
    private static class Export {
        final String id; final JavaScriptReplyProxy reply; final byte[] bytes;
        Export(String id, JavaScriptReplyProxy reply, byte[] bytes) {
            this.id=id; this.reply=reply; this.bytes=bytes;
        }
    }

    @Override public void onCreate(Bundle saved) {
        super.onCreate(saved);
        view = new WebView(this);
        setContentView(view);
        WebSettings s = view.getSettings();
        s.setJavaScriptEnabled(true);
        s.setDomStorageEnabled(true);
        s.setAllowFileAccess(false);
        s.setAllowContentAccess(false);
        s.setAllowFileAccessFromFileURLs(false);
        s.setAllowUniversalAccessFromFileURLs(false);
        s.setMixedContentMode(WebSettings.MIXED_CONTENT_NEVER_ALLOW);
        s.setMediaPlaybackRequiresUserGesture(true);
        s.setSupportMultipleWindows(false);
        s.setJavaScriptCanOpenWindowsAutomatically(false);
        s.setBuiltInZoomControls(false);
        CookieManager.getInstance().setAcceptThirdPartyCookies(view,false);
        WebViewAssetLoader assets = new WebViewAssetLoader.Builder()
                .addPathHandler("/assets/", new WebViewAssetLoader.AssetsPathHandler(this)).build();
        view.setWebViewClient(new WebViewClient() {
            @Override public WebResourceResponse shouldInterceptRequest(WebView w, WebResourceRequest r) {
                Uri u = r.getUrl();
                if (local(u)) {
                    WebResourceResponse a = assets.shouldInterceptRequest(u);
                    return a != null ? a : blocked();
                }
                String scheme=u.getScheme(), host=u.getHost(), path=u.getPath();
                if ("https".equals(scheme) && path!=null &&
                    (("cdn.jsdelivr.net".equals(host) && (path.startsWith("/npm/tesseract.js@5.1.1/") || path.startsWith("/npm/tesseract.js-core@5.1.1/")))
                    || ("tessdata.projectnaptha.com".equals(host) && path.startsWith("/4.0.0/")))) return null;
                if ("blob".equals(scheme) || "data".equals(scheme)) return null;
                return blocked();
            }
            @Override public boolean shouldOverrideUrlLoading(WebView w, WebResourceRequest r) {
                Uri u=r.getUrl();
                if (local(u)) return !"/assets/index.html".equals(u.getPath());
                if (r.isForMainFrame() && "https".equals(u.getScheme())) {
                    try { startActivity(new Intent(Intent.ACTION_VIEW,u)); }
                    catch (Exception e) { toast("リンクを開けませんでした"); }
                }
                return true;
            }
        });
        view.setWebChromeClient(new WebChromeClient() {
            @Override public boolean onShowFileChooser(WebView w, ValueCallback<Uri[]> cb, FileChooserParams params) {
                if (fileCallback!=null) fileCallback.onReceiveValue(null);
                fileCallback=cb;
                try {
                    Intent picker=params.createIntent();
                    picker.addCategory(Intent.CATEGORY_OPENABLE);
                    picker.addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION);
                    startActivityForResult(picker,OPEN);
                } catch (Exception e) { fileCallback=null; cb.onReceiveValue(null); toast("ファイルを選べませんでした"); }
                return true;
            }
            @Override public void onPermissionRequest(PermissionRequest r) {
                runOnUiThread(() -> {
                    if (!local(r.getOrigin()) || !Arrays.asList(r.getResources()).contains(PermissionRequest.RESOURCE_VIDEO_CAPTURE) || cameraRequest!=null) {
                        r.deny(); return;
                    }
                    if (checkSelfPermission(Manifest.permission.CAMERA)==PackageManager.PERMISSION_GRANTED)
                        r.grant(new String[]{PermissionRequest.RESOURCE_VIDEO_CAPTURE});
                    else { cameraRequest=r; requestPermissions(new String[]{Manifest.permission.CAMERA},CAMERA); }
                });
            }
            @Override public void onPermissionRequestCanceled(PermissionRequest r) {
                if(cameraRequest==r) cameraRequest=null;
            }
        });
        if (WebViewFeature.isFeatureSupported(WebViewFeature.WEB_MESSAGE_LISTENER)) {
            WebViewCompat.addWebMessageListener(view,"ExamAndroid",Collections.singleton(ORIGIN),
                (w,m,origin,isMain,reply) -> {
                    if (isMain && local(origin)) message(m.getData(),reply);
                });
        } else {
            toast("Android System WebViewを更新すると画像コピー・保存が使えます");
        }
        view.loadUrl(HOME);
    }

    private static boolean local(Uri u) {
        return u!=null && "https".equals(u.getScheme()) && "appassets.androidplatform.net".equals(u.getHost()) && (u.getPort()==-1 || u.getPort()==443);
    }
    private static WebResourceResponse blocked() {
        return new WebResourceResponse("text/plain","UTF-8",403,"Forbidden",Collections.emptyMap(),new ByteArrayInputStream(new byte[0]));
    }
    private void toast(String text) { Toast.makeText(this,text,Toast.LENGTH_LONG).show(); }
    private void respond(JavaScriptReplyProxy proxy,String id,boolean ok,Object value,String error) {
        runOnUiThread(() -> {
            if(isDestroyed()) return;
            try {
                JSONObject result=new JSONObject();
                result.put("id",id).put("ok",ok);
                if(ok) result.put("value",value==null?JSONObject.NULL:value);
                else result.put("error",error);
                proxy.postMessage(result.toString());
            } catch(Exception ignored) {}
        });
    }
    private void message(String raw, JavaScriptReplyProxy reply) {
        if(raw==null || raw.length()>LIMIT*4L/3+65536) return;
        String id="";
        try {
            JSONObject m=new JSONObject(raw);
            id=m.getString("id");
            final String requestId=id;
            switch(m.getString("op")) {
                case "copyText": {
                    String text=m.getString("text");
                    if(text.length()>LIMIT) throw new IOException("大きすぎます");
                    clipboard().setPrimaryClip(ClipData.newPlainText("大学受験マスター",text));
                    respond(reply,id,true,null,null);
                    break;
                }
                case "copyPng": {
                    io.execute(() -> {
                        try {
                            byte[] b=decode(m.getString("data"));
                            if(b.length<8 || b[0]!=(byte)0x89 || b[1]!=0x50 || b[2]!=0x4e || b[3]!=0x47)
                                throw new IOException("PNGではありません");
                            File dir=new File(getCacheDir(),"exam_clipboard");
                            if(!dir.exists()&&!dir.mkdirs()) throw new IOException("保存先を作成できません");
                            // A fresh URI per copy; remove older images to limit temporary data.
                            File f=File.createTempFile("answer-",".png",dir);
                            try(FileOutputStream out=new FileOutputStream(f)) { out.write(b); }
                            Uri uri=FileProvider.getUriForFile(this,getPackageName()+".files",f);
                            runOnUiThread(() -> {
                                try {
                                    clipboard().setPrimaryClip(ClipData.newUri(getContentResolver(),"答案PNG",uri));
                                    File[] old=dir.listFiles();
                                    if(old!=null) for(File prior:old) if(!prior.equals(f)) prior.delete();
                                    respond(reply,requestId,true,null,null);
                                } catch(Exception e) { respond(reply,requestId,false,null,"画像をコピーできませんでした"); }
                            });
                        } catch(Exception e) { respond(reply,requestId,false,null,"PNGの準備に失敗しました"); }
                    });
                    break;
                }
                case "readClipboard": {
                    new AlertDialog.Builder(this).setMessage("クリップボードから学習データを読み取りますか？")
                        .setPositiveButton("読み取る",(d,w)->readClipboard(reply,requestId))
                        .setNegativeButton("取消",(d,w)->respond(reply,requestId,false,null,"読み取りを取り消しました"))
                        .setOnCancelListener(d->respond(reply,requestId,false,null,"読み取りを取り消しました")).show();
                    break;
                }
                case "saveFile": {
                    if(export!=null) throw new IOException("別のファイルを保存中です");
                    String name=m.optString("filename","exam-export").replaceAll("[/\\\\\\p{Cntrl}]","_");
                    if(name.length()>120) name=name.substring(0,120);
                    String mime=m.optString("type","application/octet-stream").split(";")[0].trim().toLowerCase(Locale.ROOT);
                    if(!Arrays.asList("application/json","text/plain","text/html","image/png","image/jpeg","image/webp","application/octet-stream").contains(mime))
                        throw new IOException("未対応の保存形式です");
                    byte[] bytes=decode(m.getString("data"));
                    export=new Export(id,reply,bytes);
                    Intent intent=new Intent(Intent.ACTION_CREATE_DOCUMENT).addCategory(Intent.CATEGORY_OPENABLE)
                        .setType(mime).putExtra(Intent.EXTRA_TITLE,name);
                    try { startActivityForResult(intent,SAVE); }
                    catch(Exception e) { export=null; throw e; }
                    break;
                }
                default: throw new IOException("未対応の操作");
            }
        } catch(Exception e) { respond(reply,id,false,null,e instanceof IOException?e.getMessage():"処理できませんでした"); }
    }
    private static byte[] decode(String data) throws IOException {
        if(data.length()>LIMIT*4L/3+8) throw new IOException("ファイルは32MB以内にしてください");
        byte[] b=Base64.decode(data,Base64.DEFAULT);
        if(b.length>LIMIT) throw new IOException("ファイルは32MB以内にしてください");
        return b;
    }
    private ClipboardManager clipboard() { return (ClipboardManager)getSystemService(CLIPBOARD_SERVICE); }
    private void readClipboard(JavaScriptReplyProxy reply,String id) {
        try {
            ClipData clip=clipboard().getPrimaryClip();
            if(clip==null || clip.getItemCount()==0) {respond(reply,id,true,null,null);return;}
            ClipData.Item item=clip.getItemAt(0);
            Uri uri=item.getUri();
            if(uri!=null && "content".equals(uri.getScheme())) {
                io.execute(() -> {
                    try {
                        String mime=getContentResolver().getType(uri);
                        if(mime==null||!mime.startsWith("image/")) throw new IOException();
                        ByteArrayOutputStream out=new ByteArrayOutputStream();
                        try(InputStream in=getContentResolver().openInputStream(uri)) {
                            if(in==null) throw new IOException();
                            byte[] buf=new byte[16384]; int n;
                            while((n=in.read(buf))!=-1) { if((long)out.size()+n>LIMIT) throw new IOException(); out.write(buf,0,n); }
                        }
                        respond(reply,id,true,new JSONObject().put("type",mime).put("data",Base64.encodeToString(out.toByteArray(),Base64.NO_WRAP)),null);
                    } catch(Exception e) {respond(reply,id,false,null,"画像を読み取れませんでした");}
                });
            } else {
                String text=item.getText()==null?"":item.getText().toString();
                if(text.length()>LIMIT) throw new IOException();
                respond(reply,id,true,new JSONObject().put("type","text/plain").put("text",text),null);
            }
        } catch(Exception e) {respond(reply,id,false,null,"クリップボードを読み取れませんでした");}
    }

    @Override protected void onActivityResult(int request,int result,Intent data) {
        super.onActivityResult(request,result,data);
        if(request==OPEN && fileCallback!=null) {
            ValueCallback<Uri[]> cb=fileCallback; fileCallback=null;
            cb.onReceiveValue(WebChromeClient.FileChooserParams.parseResult(result,data));
        }
        if(request==SAVE && export!=null) {
            Export e=export; export=null;
            if(result!=RESULT_OK || data==null || data.getData()==null) {
                respond(e.reply,e.id,false,null,"保存を取り消しました"); return;
            }
            Uri uri=data.getData();
            io.execute(()->{
                try(OutputStream out=getContentResolver().openOutputStream(uri,"w")) {
                    if(out==null) throw new IOException();
                    out.write(e.bytes); out.flush();
                    respond(e.reply,e.id,true,null,null);
                    runOnUiThread(()->toast("保存しました"));
                } catch(Exception ex) {respond(e.reply,e.id,false,null,"ファイルを保存できませんでした");}
            });
        }
    }
    @Override public void onRequestPermissionsResult(int r,String[] p,int[] g) {
        super.onRequestPermissionsResult(r,p,g);
        if(r==CAMERA && cameraRequest!=null) {
            PermissionRequest c=cameraRequest; cameraRequest=null;
            if(g.length>0&&g[0]==PackageManager.PERMISSION_GRANTED) c.grant(new String[]{PermissionRequest.RESOURCE_VIDEO_CAPTURE});
            else c.deny();
        }
    }
    @Override protected void onPause() { super.onPause(); if(view!=null) view.onPause(); }
    @Override protected void onResume() { super.onResume(); if(view!=null)view.onResume(); }
    @Override public void onBackPressed() {
        if(view.canGoBack()) view.goBack();
        else new AlertDialog.Builder(this).setMessage("大学受験マスターを閉じますか？")
            .setPositiveButton("閉じる",(d,w)->finish()).setNegativeButton("取消",null).show();
    }
    @Override protected void onDestroy() {
        if(fileCallback!=null) fileCallback.onReceiveValue(null);
        if(cameraRequest!=null) cameraRequest.deny();
        if(view!=null) {view.destroy();view=null;}
        io.shutdown();
        super.onDestroy();
    }
}
