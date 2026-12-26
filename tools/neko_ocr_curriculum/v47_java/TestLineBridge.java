import jp.nekoasuka.studyocr.NekoOcrLine;
import java.io.IOException;
public class TestLineBridge {
    public static void main(String[] args) throws Exception {
        try {new NekoOcrLine("missing","missing");throw new AssertionError("missing model");} catch(IOException expected) {}
        // Mock engine returns two IDs: ASCII and supplementary CJK.
        try(NekoOcrLine o=new NekoOcrLine("mock","mock")) {
            if(!"A𠮷".equals(o.recognizeRgb(new byte[12],2,2,6,1)))throw new AssertionError("UTF8");
            try {o.recognizeRgb(new byte[5],2,2,6,1);throw new AssertionError("short RGB");}catch(IllegalArgumentException expected){}
            try {o.recognizeRgb(new byte[12],2,2,6,0);throw new AssertionError("threads");}catch(IllegalArgumentException expected){}
            o.close();o.close();
            try {o.recognizeRgb(new byte[12],2,2,6,1);throw new AssertionError("closed");}catch(IllegalStateException expected){}
        }
        try { new NekoOcrLine("mock","mock","invalid"); throw new AssertionError("invalid bank"); } catch(IOException expected) {}
        try(NekoOcrLine o=new NekoOcrLine("mock","mock","mock")) {
            if(!"A𠮷".equals(o.recognizeRgb(new byte[12],2,2,6,1)))throw new AssertionError("bank UTF8");
        }
        System.out.println("JNI mock boundary tests PASS");
    }
}
