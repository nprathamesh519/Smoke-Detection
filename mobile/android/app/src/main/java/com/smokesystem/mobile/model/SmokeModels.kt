package com.smokesystem.mobile.model

enum class CameraResolutionPreset(
    val width: Int,
    val height: Int,
    val label: String,
) {
    HD_720P(1280, 720, "1280 × 720 (720p)"),
    VGA_480P(640, 480, "640 × 480 (480p)"),
    QHD_540P(960, 540, "960 × 540 (540p)"),
}

enum class StreamDisplayMode(
    val label: String,
    val path: String,
) {
    COMPARE("Side-by-Side", "/api/stream/compare"),
    ORIGINAL("Original", "/api/stream/original"),
    ENHANCED("AI Enhanced", "/api/stream/enhanced"),
}

enum class ConnectionState(val displayLabel: String) {
    DISCONNECTED("DISCONNECTED"),
    CONNECTING("CONNECTING"),
    CONNECTED("CONNECTED"),
    AUTH_ERROR("AUTH ERROR"),
    MODEL_NOT_READY("MODEL NOT READY"),
    ERROR("CONNECTION ERROR"),
}

data class ServerSettings(
    val serverIp: String = "",
    val port: Int = 8000,
    val resolution: CameraResolutionPreset = CameraResolutionPreset.HD_720P,
    val jpegQuality: Int = 80,
    val uploadFps: Int = 10,
    val timeoutSeconds: Int = 5,
    val preferredDisplayMode: StreamDisplayMode = StreamDisplayMode.COMPARE,
    val enhancementEnabled: Boolean = true,
) {
    fun baseUrlOrNull(): String? {
        val clean = serverIp.trim()
        if (clean.isEmpty() || port !in 1..65535) return null
        return "http://$clean:$port"
    }
}

data class HealthStatus(
    val status: String,
    val phase: String,
    val service: String,
    val timestamp: String,
    val modelStatus: String,
    val storageStatus: String,
    val device: String,
)

data class ModelStatusInfo(
    val modelStatus: String,
    val statusIndicator: String,
    val modelName: String,
    val trained: Boolean,
    val loaded: Boolean,
    val checkpointLoadedOnce: Boolean,
    val loadCount: Int,
    val epoch: Int?,
    val totalParameters: Long?,
    val parameterSizeMb: Double?,
    val device: String,
    val precision: String,
    val enhancementEnabled: Boolean,
    val lastGpuError: String?,
    val message: String,
)

data class CameraStatusInfo(
    val cameraStatus: String,
    val statusIndicator: String,
    val connected: Boolean,
    val active: Boolean,
    val sourceType: String?,
    val source: String?,
    val queueSize: Int,
    val maxFrameQueue: Int,
    val droppedFrames: Int,
    val framesReceived: Int,
    val framesProcessed: Int,
    val lastError: String?,
    val message: String,
)

data class PerformanceMetrics(
    val captureMs: Double?,
    val decodeMs: Double?,
    val preprocessMs: Double?,
    val inferenceMs: Double?,
    val postprocessMs: Double?,
    val totalLatencyMs: Double?,
    val cameraFps: Double?,
    val inferenceFps: Double?,
    val outputStreamFps: Double?,
    val framesReceived: Int,
    val framesProcessed: Int,
    val framesDropped: Int,
    val gpuAllocatedMb: Double?,
    val gpuFreeMb: Double?,
    val cpuRamRssMb: Double?,
)

data class SystemStatusResponse(
    val status: String,
    val phase: String,
    val statusIndicator: String,
    val device: String,
    val precision: String,
    val enhancementEnabled: Boolean,
    val lanMode: Boolean,
    val tokenRequired: Boolean,
    val tokenConfigured: Boolean,
    val model: ModelStatusInfo,
    val camera: CameraStatusInfo,
    val performance: PerformanceMetrics,
)

data class FrameUploadResponse(
    val accepted: Boolean,
    val frameSeq: Int,
    val statusIndicator: String,
    val enhancementApplied: Boolean,
    val decodeMs: Double?,
    val inferenceMs: Double?,
    val totalLatencyMs: Double?,
    val warning: String?,
)

data class SessionTelemetry(
    val captureFps: Double = 0.0,
    val uploadFps: Double = 0.0,
    val avgUploadLatencyMs: Double = 0.0,
    val framesSent: Long = 0L,
    val framesFailed: Long = 0L,
    val framesDroppedLocal: Long = 0L,
    val framesDroppedBackend: Int = 0,
    val mjpegDisplayFps: Double = 0.0,
    val reconnectCount: Int = 0,
    val streamingActive: Boolean = false,
    val mjpegStatus: String = "IDLE",
    val lastError: String? = null,
)
