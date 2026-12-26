package jp.nekoasuka.studyocr;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.util.Objects;

/** Development-only line recognizer. Files must be copied from trusted assets
 * to private storage before construction. Does not perform page detection. */
public final class NekoOcrLine implements AutoCloseable {
    static { System.loadLibrary("nekoocr"); }
    private long handle;
    private static native long nativeOpen(String visual, String head, String glyph) throws IOException;
    private static native void nativeClose(long handle);
    private static native byte[] nativeRecognize(long handle, byte[] rgb, int width, int height, int stride, int workers, boolean page) throws IOException;
    public NekoOcrLine(String visualPath, String headPath) throws IOException {
        this(visualPath,headPath,null);
    }
    /** Optional exact-glyph bank; null retains V46 recognition. */
    public NekoOcrLine(String visualPath, String headPath, String glyphPath) throws IOException {
        handle = nativeOpen(Objects.requireNonNull(visualPath), Objects.requireNonNull(headPath),glyphPath);
        if (handle == 0) throw new IOException("OCR open failed");
    }
    /** Packed RGB8 input (positive row stride); serialized per instance. */
    public synchronized String recognizeRgb(byte[] rgb,int width,int height,int stride,int workers) throws IOException {
        return recognizeRgb(rgb,width,height,stride,workers,false);
    }
    synchronized String recognizeRgb(byte[] rgb,int width,int height,int stride,int workers,boolean page) throws IOException {
        if (handle == 0) throw new IllegalStateException("OCR closed");
        Objects.requireNonNull(rgb);
        if (width <= 0 || height <= 0 || width > 32768 || height > 32768 || stride < (long) width*3 ||
            (long)(height-1)*stride+(long)width*3 > rgb.length || workers < 1 || workers > 4)
            throw new IllegalArgumentException("invalid RGB line");
        byte[] bytes = nativeRecognize(handle,rgb,width,height,stride,workers,page);
        if (bytes == null) throw new IOException("OCR empty response");
        return new String(bytes,StandardCharsets.UTF_8);
    }
    @Override public synchronized void close() {
        if (handle != 0) { nativeClose(handle); handle=0; }
    }
}
