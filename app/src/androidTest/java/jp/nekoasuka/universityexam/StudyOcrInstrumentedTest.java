package jp.nekoasuka.universityexam;

import android.os.SystemClock;
import android.util.Log;
import android.view.View;
import android.view.ViewGroup;
import android.webkit.WebView;
import androidx.test.core.app.ActivityScenario;
import androidx.test.ext.junit.runners.AndroidJUnit4;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicReference;
import org.json.JSONObject;
import org.json.JSONTokener;
import org.junit.Test;
import org.junit.runner.RunWith;
import static org.junit.Assert.*;

/** Exercises the real WebView-to-native bridge with a synthetic image (no learner data). */
@RunWith(AndroidJUnit4.class)
public class StudyOcrInstrumentedTest {
    private WebView locate(View view) {
        if (view instanceof WebView) return (WebView) view;
        if (view instanceof ViewGroup) {
            ViewGroup group=(ViewGroup)view;
            for (int i=0;i<group.getChildCount();i++){
                WebView w=locate(group.getChildAt(i));
                if(w!=null)return w;
            }
        }
        return null;
    }
    private String evaluate(ActivityScenario<MainActivity> s, String script) throws Exception {
        CountDownLatch latch=new CountDownLatch(1);
        AtomicReference<String> value=new AtomicReference<>();
        s.onActivity(a -> {
            WebView w=locate(a.findViewById(android.R.id.content));
            assertNotNull(w);
            w.evaluateJavascript(script,r->{value.set(r);latch.countDown();});
        });
        assertTrue("WebView JavaScript timeout",latch.await(10,TimeUnit.SECONDS));
        return value.get();
    }
    @Test public void localWebViewOcrOnSyntheticScore() throws Exception {
        long launchStart=SystemClock.elapsedRealtime();
        try (ActivityScenario<MainActivity> scenario=ActivityScenario.launch(MainActivity.class)) {
            boolean ready=false;
            for(int i=0;i<60;i++){
                if("true".equals(evaluate(scenario,"location.origin==='https://appassets.androidplatform.net' && !!window.StudyOcr"))){ready=true;break;}
                Thread.sleep(500);
            }
            assertTrue("Local WebView and OCR bridge available",ready);
            Log.i("ExamPerf","Local WebView bridge ready in "+(SystemClock.elapsedRealtime()-launchStart)+" ms (emulator)");
            long ocrStart=SystemClock.elapsedRealtime();
            evaluate(scenario,"(function(){window.__ocrSmoke=null;const c=document.createElement('canvas');c.width=720;c.height=160;const x=c.getContext('2d');x.fillStyle='white';x.fillRect(0,0,720,160);x.fillStyle='black';x.font='bold 72px sans-serif';x.fillText('85/100',35,108);window.StudyOcr.recognize(c).then(r=>window.__ocrSmoke={ok:true,engine:r.engine,text:r.text}).catch(e=>window.__ocrSmoke={ok:false,error:String(e)});return true;})()");
            JSONObject result=null;
            for(int i=0;i<260;i++){
                String raw=evaluate(scenario,"window.__ocrSmoke?JSON.stringify(window.__ocrSmoke):null");
                if(raw!=null && !raw.equals("null")){
                    result=new JSONObject((String)new JSONTokener(raw).nextValue());break;
                }
                Thread.sleep(1000);
            }
            assertNotNull("OCR timed out",result);
            assertTrue(result.toString(),result.optBoolean("ok"));
            assertEquals("PP-OCRv6 small",result.getString("engine"));
            Log.i("ExamPerf","Synthetic score OCR round trip in "+(SystemClock.elapsedRealtime()-ocrStart)+" ms (includes polling, emulator)");
            assertTrue("Synthetic score not recognized: "+result.getString("text"),result.getString("text").replaceAll("\\s+","").contains("85/100"));
        }
    }
}
