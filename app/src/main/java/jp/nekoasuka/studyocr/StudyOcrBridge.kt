package jp.nekoasuka.studyocr

import android.app.Activity
import android.graphics.BitmapFactory
import android.util.Base64
import android.webkit.WebView
import androidx.webkit.JavaScriptReplyProxy
import androidx.webkit.WebViewCompat
import androidx.webkit.WebViewFeature
import com.paddle.ocr.PaddleOCR
import com.paddle.ocr.PaddleOCRConfig
import com.paddle.ocr.EngineConfig
import com.paddle.ocr.util.OpenCVUtils
import kotlinx.coroutines.*
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import org.json.JSONArray
import org.json.JSONObject

/**
 * Origin-restricted, local-only bridge shared by the two study apps.
 * Images never leave the device. No database access or automatic grade writes.
 */
class StudyOcrBridge(private val activity: Activity, web: WebView) {
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
    private val lock = Mutex()
    private var engine: PaddleOCR? = null
    @Volatile private var closed = false

    init {
        if (WebViewFeature.isFeatureSupported(WebViewFeature.WEB_MESSAGE_LISTENER)) {
            WebViewCompat.addWebMessageListener(web, "StudyOcrPort", setOf(ORIGIN)) { _, msg, origin, main, reply ->
                if (main && origin.toString().trimEnd('/') == ORIGIN &&
                    msg.type == androidx.webkit.WebMessageCompat.TYPE_STRING && !closed) {
                    receive(msg.data, reply)
                }
            }
        }
    }

    private fun reply(proxy: JavaScriptReplyProxy, id: String, value: JSONObject?, error: String?) {
        activity.runOnUiThread {
            if (closed || activity.isDestroyed) return@runOnUiThread
            runCatching {
                val result = JSONObject().put("id", id).put("ok", error == null)
                if (error == null) result.put("value", value) else result.put("error", error)
                proxy.postMessage(result.toString())
            }
        }
    }

    private fun receive(raw: String?, proxy: JavaScriptReplyProxy) {
        if (raw == null || raw.length > MAX_BYTES * 4L / 3 + 4096) return
        val req = try { JSONObject(raw) } catch (_: Exception) { return }
        val id = req.optString("id")
        if (id.length !in 1..40 || req.optString("op") != "recognize") return
        if (!lock.tryLock()) {
            reply(proxy, id, null, "別の画像を認識中です。終了後に再実行してください。")
            return
        }
        scope.launch {
            try {
                val encoded = req.getString("data")
                require(encoded.length <= MAX_BYTES * 4L / 3 + 8)
                val bytes = Base64.decode(encoded, Base64.DEFAULT)
                require(bytes.size in 1..MAX_BYTES)
                val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
                BitmapFactory.decodeByteArray(bytes, 0, bytes.size, bounds)
                require(bounds.outWidth > 0 && bounds.outHeight > 0)
                require(bounds.outWidth <= 6000 && bounds.outHeight <= 6000 &&
                    bounds.outWidth.toLong() * bounds.outHeight <= MAX_PIXELS)
                val ocr = engine ?: run {
                    check(OpenCVUtils.init(activity.applicationContext))
                    PaddleOCR.create(
                        context = activity.applicationContext,
                        config = PaddleOCRConfig(recScoreThresh = 0.0f, recBatchSize = 1),
                        engineConfig = EngineConfig(numThreads = minOf(4, Runtime.getRuntime().availableProcessors())),
                        detModelAssetPath = "models/det/inference.onnx",
                        recModelAssetPath = "models/rec/inference.onnx",
                        recConfigAssetPath = "models/rec/inference.yml"
                    ).also { engine = it }
                }
                val output = ocr.recognize(bytes)
                val lines = JSONArray()
                val texts = ArrayList<String>()
                var certainty = 0.0
                var weight = 0
                for (line in output.results) {
                    val t = line.text.trim()
                    if (t.isEmpty()) continue
                    val p = line.confidence.toDouble().let { if (it.isFinite()) it.coerceIn(0.0, 1.0) else 0.0 }
                    lines.put(JSONObject().put("text", t).put("confidence", p))
                    texts.add(t)
                    certainty += p * t.length
                    weight += t.length
                }
                val response = JSONObject().put("engine", "PP-OCRv6 small")
                    .put("text", texts.joinToString("\n")).put("lines", lines)
                    .put("confidence", if (weight == 0) 0.0 else 100 * certainty / weight)
                    .put("elapsedMs", output.totalTimeMs)
                reply(proxy, id, response, null)
            } catch (_: CancellationException) {
                // Activity closed; no stale result is committed.
            } catch (_: IllegalArgumentException) {
                reply(proxy, id, null, "対象画像の形式またはサイズを確認してください。")
            } catch (_: Throwable) {
                // No recognized data or image bytes written to logs.
                reply(proxy, id, null, "PP-OCRv6 smallの認識に失敗しました。画像を確認し、手入力または再試行してください。")
            } finally { lock.unlock() }
        }
    }

    fun close() {
        closed = true
        // Do not free native inference sessions while a recognition is in progress.
        scope.launch {
            lock.withLock {
                runCatching { engine?.release() }
                engine = null
            }
            scope.cancel()
        }
    }

    companion object {
        private const val ORIGIN = "https://appassets.androidplatform.net"
        private const val MAX_BYTES = 16 * 1024 * 1024
        private const val MAX_PIXELS = 12_000_000L
    }
}
