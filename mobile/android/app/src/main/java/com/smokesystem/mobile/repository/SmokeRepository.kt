package com.smokesystem.mobile.repository

import android.graphics.Bitmap
import androidx.lifecycle.DefaultLifecycleObserver
import androidx.lifecycle.LifecycleOwner
import com.smokesystem.mobile.model.CameraStatusInfo
import com.smokesystem.mobile.model.ConnectionState
import com.smokesystem.mobile.model.ModelStatusInfo
import com.smokesystem.mobile.model.ServerSettings
import com.smokesystem.mobile.model.SessionTelemetry
import com.smokesystem.mobile.model.StreamDisplayMode
import com.smokesystem.mobile.model.SystemStatusResponse
import com.smokesystem.mobile.network.ApiAuthException
import com.smokesystem.mobile.network.ApiService
import com.smokesystem.mobile.network.ConnectionManager
import com.smokesystem.mobile.network.MjpegClient
import com.smokesystem.mobile.network.NetworkAvailabilityChecker
import com.smokesystem.mobile.utils.BoundedFrameQueue
import com.smokesystem.mobile.utils.CredentialAndSettingsStore
import com.smokesystem.mobile.utils.NetworkValidator
import com.smokesystem.mobile.utils.SafeLogger
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.getAndUpdate
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import java.util.concurrent.atomic.AtomicBoolean

data class SmokeUiState(
    val settings: ServerSettings = ServerSettings(),
    val tokenStatusText: String = "Not set",
    val connectionState: ConnectionState = ConnectionState.DISCONNECTED,
    val connectionMessage: String = "Not connected to laptop server.",
    val resolvedBaseUrl: String? = null,
    val modelStatus: ModelStatusInfo? = null,
    val cameraStatus: CameraStatusInfo? = null,
    val systemStatus: SystemStatusResponse? = null,
    val telemetry: SessionTelemetry = SessionTelemetry(),
    val activeStreamMode: StreamDisplayMode = StreamDisplayMode.COMPARE,
    val hasFlash: Boolean = false,
    val flashEnabled: Boolean = false,
    val isFrontCamera: Boolean = false,
)

/**
 * Coordinates connection checks, bounded upload queue, live telemetry, MJPEG viewing,
 * and lifecycle-safe teardown (no cloud upload, no on-device CNN inference).
 */
class SmokeRepository(
    private val store: CredentialAndSettingsStore,
    private val networkChecker: NetworkAvailabilityChecker,
    private val apiService: ApiService = ApiService(),
    private val mjpegClient: MjpegClient = MjpegClient(),
    private val queueCapacity: Int = 2,
) : DefaultLifecycleObserver {

    private val connectionManager = ConnectionManager(apiService, networkChecker)
    private val uploadQueue = BoundedFrameQueue<ByteArray>(maxSize = queueCapacity)
    private val repoScope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
    private val sessionMutex = Mutex()
    private val stopping = AtomicBoolean(false)

    private var uploadJob: Job? = null
    private var statusPollJob: Job? = null

    private val _uiState = MutableStateFlow(
        SmokeUiState(
            settings = store.loadSettings(),
            tokenStatusText = store.maskedTokenStatus(),
            activeStreamMode = store.loadSettings().preferredDisplayMode,
        ),
    )
    val uiState: StateFlow<SmokeUiState> = _uiState.asStateFlow()

    private val _latestMjpegBitmap = MutableStateFlow<Bitmap?>(null)
    val latestMjpegBitmap: StateFlow<Bitmap?> = _latestMjpegBitmap.asStateFlow()

    private val uploadLatenciesMs = ArrayDeque<Double>(30)
    private val uploadTimestampsNs = ArrayDeque<Long>(30)

    fun saveSettings(newSettings: ServerSettings, newApiToken: String?) {
        val sanitized = newSettings.copy(
            serverIp = newSettings.serverIp.trim(),
            port = NetworkValidator.validatePort(newSettings.port).getOrDefault(8000),
            jpegQuality = NetworkValidator.clampJpegQuality(newSettings.jpegQuality),
            uploadFps = NetworkValidator.clampUploadFps(newSettings.uploadFps),
            timeoutSeconds = NetworkValidator.clampTimeoutSeconds(newSettings.timeoutSeconds),
        )
        store.saveSettings(sanitized)
        if (!newApiToken.isNullOrBlank()) {
            store.saveApiToken(newApiToken)
        }
        apiService.updateTimeout(sanitized.timeoutSeconds)
        mjpegClient.updateTimeout(sanitized.timeoutSeconds)
        _uiState.update {
            it.copy(
                settings = sanitized,
                tokenStatusText = store.maskedTokenStatus(),
                activeStreamMode = sanitized.preferredDisplayMode,
            )
        }
    }

    fun clearSavedToken() {
        store.clearApiToken()
        _uiState.update { it.copy(tokenStatusText = store.maskedTokenStatus()) }
    }

    suspend fun connectToLaptop(): ConnectionState {
        _uiState.update {
            it.copy(
                connectionState = ConnectionState.CONNECTING,
                connectionMessage = "Checking laptop backend and SmokeNet-Lite readiness...",
            )
        }
        val settings = _uiState.value.settings
        val token = store.readApiToken()
        val result = connectionManager.connectAndVerify(settings, token)
        _uiState.update {
            it.copy(
                connectionState = result.connectionState,
                connectionMessage = result.message,
                resolvedBaseUrl = result.baseUrl,
                modelStatus = result.modelStatus,
                systemStatus = result.systemStatus,
                cameraStatus = result.systemStatus?.camera,
            )
        }
        return result.connectionState
    }

    suspend fun startPushStreamingSession(): Result<CameraStatusInfo> = sessionMutex.withLock {
        var baseUrl = _uiState.value.resolvedBaseUrl
        var conn = _uiState.value.connectionState
        if (baseUrl == null || (conn != ConnectionState.CONNECTED && conn != ConnectionState.MODEL_NOT_READY)) {
            conn = connectToLaptop()
            baseUrl = _uiState.value.resolvedBaseUrl
        }
        if (baseUrl == null || conn == ConnectionState.AUTH_ERROR || conn == ConnectionState.ERROR || conn == ConnectionState.DISCONNECTED) {
            val msg = _uiState.value.connectionMessage
            return Result.failure(IllegalStateException(msg))
        }

        val token = store.readApiToken()
        val settings = _uiState.value.settings
        val startResult = apiService.startPushSession(
            baseUrl = baseUrl,
            apiToken = token,
            targetFps = settings.uploadFps,
            enhancementEnabled = settings.enhancementEnabled,
        )
        startResult.onFailure { err ->
            val nextConn = if (err is ApiAuthException) ConnectionState.AUTH_ERROR else ConnectionState.ERROR
            _uiState.update {
                it.copy(
                    connectionState = nextConn,
                    connectionMessage = err.message ?: "Failed to start backend session.",
                )
            }
            return Result.failure(err)
        }

        val camStat = startResult.getOrThrow()
        uploadQueue.clear()
        uploadQueue.resetDroppedCount()
        synchronized(uploadLatenciesMs) {
            uploadLatenciesMs.clear()
            uploadTimestampsNs.clear()
        }

        _uiState.update {
            it.copy(
                cameraStatus = camStat,
                telemetry = SessionTelemetry(streamingActive = true),
            )
        }
        startUploadWorker(baseUrl, token)
        startStatusPolling(baseUrl)
        return Result.success(camStat)
    }

    fun enqueueCapturedJpeg(jpegBytes: ByteArray) {
        if (!_uiState.value.telemetry.streamingActive) return
        uploadQueue.pushDropOldest(jpegBytes)
        _uiState.update { state ->
            state.copy(
                telemetry = state.telemetry.copy(
                    framesDroppedLocal = uploadQueue.droppedCount(),
                ),
            )
        }
    }

    fun updateCaptureFps(fps: Double) {
        _uiState.update { state ->
            state.copy(telemetry = state.telemetry.copy(captureFps = fps))
        }
    }

    suspend fun stopStreamingSession() {
        if (!stopping.compareAndSet(false, true)) return
        try {
            sessionMutex.withLock {
                uploadJob?.cancel()
                uploadJob = null
                statusPollJob?.cancel()
                statusPollJob = null
                uploadQueue.clear()

                val baseUrl = _uiState.value.resolvedBaseUrl
                val token = store.readApiToken()
                if (baseUrl != null) {
                    val stopRes = apiService.stopCameraSession(baseUrl, token)
                    stopRes.onSuccess { cam ->
                        _uiState.update { it.copy(cameraStatus = cam) }
                    }
                }
                _uiState.update { state ->
                    state.copy(
                        telemetry = state.telemetry.copy(
                            streamingActive = false,
                            uploadFps = 0.0,
                        ),
                    )
                }
            }
        } finally {
            stopping.set(false)
        }
    }

    suspend fun toggleBackendEnhancement(enabled: Boolean): Result<ModelStatusInfo> {
        val baseUrl = _uiState.value.resolvedBaseUrl
            ?: return Result.failure(IllegalStateException("Connect to the laptop backend first."))
        val token = store.readApiToken()
        val res = apiService.updateEnhancementConfig(baseUrl, token, enabled)
        res.onSuccess { model ->
            val updated = _uiState.value.settings.copy(enhancementEnabled = enabled)
            store.saveSettings(updated)
            _uiState.update { it.copy(settings = updated, modelStatus = model) }
        }
        return res
    }

    fun startResultStream(mode: StreamDisplayMode) {
        val baseUrl = _uiState.value.resolvedBaseUrl
        if (baseUrl == null) {
            _uiState.update {
                it.copy(
                    activeStreamMode = mode,
                    telemetry = it.telemetry.copy(mjpegStatus = "DISCONNECTED", lastError = "Not connected to laptop."),
                )
            }
            return
        }
        _uiState.update { it.copy(activeStreamMode = mode) }
        val url = "${baseUrl.trimEnd('/')}${mode.path}"
        mjpegClient.startStream(
            scope = repoScope,
            streamUrl = url,
            onBitmap = { bmp, fps ->
                val prev = _latestMjpegBitmap.getAndUpdate { bmp }
                if (prev != null && prev != bmp && !prev.isRecycled) {
                    // Do not force-recycle synchronously if Compose frame hasn't swapped; releasing reference lets GC reclaim cleanly.
                }
                _uiState.update { state ->
                    state.copy(
                        telemetry = state.telemetry.copy(
                            mjpegDisplayFps = fps,
                            mjpegStatus = "STREAMING",
                            lastError = null,
                        ),
                    )
                }
            },
            onStatusChanged = { status, reconnects ->
                _uiState.update { state ->
                    state.copy(
                        telemetry = state.telemetry.copy(
                            mjpegStatus = status,
                            reconnectCount = reconnects,
                        ),
                    )
                }
            },
            onStreamError = { err ->
                _uiState.update { state ->
                    state.copy(telemetry = state.telemetry.copy(lastError = err))
                }
            },
        )
    }

    fun stopResultStream() {
        mjpegClient.stopStream()
        _latestMjpegBitmap.value = null
        _uiState.update { state ->
            state.copy(
                telemetry = state.telemetry.copy(
                    mjpegDisplayFps = 0.0,
                    mjpegStatus = "IDLE",
                ),
            )
        }
    }

    fun updateCameraControlsState(hasFlash: Boolean? = null, flashEnabled: Boolean? = null, isFront: Boolean? = null) {
        _uiState.update { state ->
            state.copy(
                hasFlash = hasFlash ?: state.hasFlash,
                flashEnabled = flashEnabled ?: state.flashEnabled,
                isFrontCamera = isFront ?: state.isFrontCamera,
            )
        }
    }

    private fun startUploadWorker(baseUrl: String, token: String) {
        uploadJob?.cancel()
        uploadJob = repoScope.launch {
            var retryBackoffMs = 250L
            while (isActive && _uiState.value.telemetry.streamingActive) {
                val jpeg = uploadQueue.popLatestAndDropStale()
                if (jpeg == null) {
                    delay(12)
                    continue
                }

                val t0 = System.nanoTime()
                val res = apiService.uploadFrame(baseUrl, token, jpeg, sync = false)
                val latencyMs = (System.nanoTime() - t0) / 1_000_000.0

                if (res.isSuccess) {
                    retryBackoffMs = 250L
                    val (avgLatency, fps) = recordUploadStats(latencyMs, System.nanoTime())
                    _uiState.update { state ->
                        state.copy(
                            telemetry = state.telemetry.copy(
                                framesSent = state.telemetry.framesSent + 1,
                                framesDroppedLocal = uploadQueue.droppedCount(),
                                avgUploadLatencyMs = avgLatency,
                                uploadFps = fps,
                                lastError = null,
                            ),
                        )
                    }
                } else {
                    val err = res.exceptionOrNull()
                    if (err is ApiAuthException) {
                        SafeLogger.w("Stopping stream due to LAN authentication failure")
                        _uiState.update { state ->
                            state.copy(
                                connectionState = ConnectionState.AUTH_ERROR,
                                connectionMessage = err.message ?: "Authentication failed.",
                                telemetry = state.telemetry.copy(
                                    streamingActive = false,
                                    framesFailed = state.telemetry.framesFailed + 1,
                                    lastError = err.message,
                                ),
                            )
                        }
                        break
                    }
                    _uiState.update { state ->
                        state.copy(
                            telemetry = state.telemetry.copy(
                                framesFailed = state.telemetry.framesFailed + 1,
                                lastError = err?.message ?: "Upload error",
                            ),
                        )
                    }
                    delay(retryBackoffMs)
                    retryBackoffMs = minOf(retryBackoffMs * 2, 2000L)
                }
            }
        }
    }

    private fun startStatusPolling(baseUrl: String) {
        statusPollJob?.cancel()
        statusPollJob = repoScope.launch {
            while (isActive && _uiState.value.telemetry.streamingActive) {
                delay(1500)
                apiService.fetchSystemStatus(baseUrl).onSuccess { sys ->
                    _uiState.update { state ->
                        state.copy(
                            systemStatus = sys,
                            modelStatus = sys.model,
                            cameraStatus = sys.camera,
                            telemetry = state.telemetry.copy(
                                framesDroppedBackend = sys.performance.framesDropped,
                            ),
                        )
                    }
                }.onFailure { err ->
                    _uiState.update { state ->
                        state.copy(
                            telemetry = state.telemetry.copy(lastError = err.message),
                        )
                    }
                }
            }
        }
    }

    private fun recordUploadStats(latencyMs: Double, nowNs: Long): Pair<Double, Double> {
        synchronized(uploadLatenciesMs) {
            uploadLatenciesMs.addLast(latencyMs)
            uploadTimestampsNs.addLast(nowNs)
            if (uploadLatenciesMs.size > 30) uploadLatenciesMs.removeFirst()
            if (uploadTimestampsNs.size > 30) uploadTimestampsNs.removeFirst()
            val avgLat = uploadLatenciesMs.average()
            val fps = if (uploadTimestampsNs.size >= 2) {
                val span = (uploadTimestampsNs.last() - uploadTimestampsNs.first()) / 1_000_000_000.0
                if (span > 0.0) (uploadTimestampsNs.size - 1) / span else 0.0
            } else {
                0.0
            }
            return Pair(avgLat, fps)
        }
    }

    override fun onStop(owner: LifecycleOwner) {
        // Release active streams cleanly when app backgrounds or screen locks
        stopResultStream()
        repoScope.launch {
            stopStreamingSession()
        }
    }

    fun shutdown() {
        stopResultStream()
        uploadJob?.cancel()
        statusPollJob?.cancel()
        uploadQueue.clear()
    }
}
