package com.smokesystem.mobile.network

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import com.smokesystem.mobile.utils.SafeLogger
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import okhttp3.Call
import okhttp3.OkHttpClient
import okhttp3.Request
import kotlin.math.min

/**
 * Resiliant MJPEG HTTP stream reader with bounded exponential backoff and bitmap release hygiene.
 */
class MjpegClient(
    private var streamClient: OkHttpClient = ApiClient.createStreamClient(5),
) {
    @Volatile
    private var activeCall: Call? = null
    private var streamJob: Job? = null

    fun updateTimeout(connectTimeoutSeconds: Int) {
        streamClient = ApiClient.createStreamClient(connectTimeoutSeconds)
    }

    fun startStream(
        scope: CoroutineScope,
        streamUrl: String,
        onBitmap: (Bitmap, Double) -> Unit,
        onStatusChanged: (status: String, reconnectCount: Int) -> Unit,
        onStreamError: (String) -> Unit,
    ) {
        stopStream()
        streamJob = scope.launch(Dispatchers.IO) {
            var reconnects = 0
            var backoffMs = INITIAL_BACKOFF_MS
            val frameTimestamps = ArrayDeque<Long>(30)

            while (isActive) {
                onStatusChanged(if (reconnects == 0) "CONNECTING" else "RECONNECTING ($reconnects)", reconnects)
                val request = Request.Builder().url(streamUrl).get().build()
                val call = streamClient.newCall(request)
                activeCall = call

                try {
                    call.execute().use { response ->
                        if (!response.isSuccessful || response.body == null) {
                            throw IllegalStateException("Stream returned HTTP ${response.code}")
                        }
                        onStatusChanged("STREAMING", reconnects)
                        backoffMs = INITIAL_BACKOFF_MS

                        MjpegParser.readFrames(
                            inputStream = response.body!!.byteStream(),
                            shouldStop = { !isActive },
                            onInvalidFrame = {
                                SafeLogger.w("Skipped invalid JPEG frame in MJPEG stream")
                            },
                        ) { jpegBytes ->
                            if (!isActive) return@readFrames
                            val decoded = BitmapFactory.decodeByteArray(jpegBytes, 0, jpegBytes.size)
                            if (decoded != null) {
                                val now = System.nanoTime()
                                frameTimestamps.addLast(now)
                                if (frameTimestamps.size > 30) {
                                    frameTimestamps.removeFirst()
                                }
                                val fps = if (frameTimestamps.size >= 2) {
                                    val spanSec = (frameTimestamps.last() - frameTimestamps.first()) / 1_000_000_000.0
                                    if (spanSec > 0.0) (frameTimestamps.size - 1) / spanSec else 0.0
                                } else {
                                    0.0
                                }
                                onBitmap(decoded, fps)
                            }
                        }
                    }
                } catch (exc: Exception) {
                    if (!isActive) break
                    val msg = SafeLogger.redact(exc.message ?: "Stream disconnected")
                    SafeLogger.w("MJPEG stream interrupted: $msg")
                    onStreamError(msg)
                } finally {
                    activeCall = null
                }

                if (!isActive) break
                reconnects += 1
                onStatusChanged("RECONNECTING ($reconnects)", reconnects)
                delay(backoffMs)
                backoffMs = min(backoffMs * 2, MAX_BACKOFF_MS)
            }
            onStatusChanged("IDLE", reconnects)
        }
    }

    fun stopStream() {
        streamJob?.cancel()
        streamJob = null
        activeCall?.cancel()
        activeCall = null
    }

    private companion object {
        const val INITIAL_BACKOFF_MS = 1000L
        const val MAX_BACKOFF_MS = 8000L
    }
}
