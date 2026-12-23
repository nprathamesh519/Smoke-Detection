package com.smokesystem.mobile.network

import com.smokesystem.mobile.model.CameraStatusInfo
import com.smokesystem.mobile.model.FrameUploadResponse
import com.smokesystem.mobile.model.HealthStatus
import com.smokesystem.mobile.model.ModelStatusInfo
import com.smokesystem.mobile.model.PerformanceMetrics
import com.smokesystem.mobile.model.SystemStatusResponse
import com.smokesystem.mobile.utils.SafeLogger
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import org.json.JSONObject
import java.io.IOException
import java.net.ConnectException
import java.net.SocketTimeoutException
import java.net.UnknownHostException

class ApiAuthException(message: String) : IOException(message)

class ApiHttpException(val statusCode: Int, message: String) : IOException(message)

class ApiService(
    private var client: OkHttpClient = ApiClient.createRestClient(5),
) {
    fun updateTimeout(timeoutSeconds: Int) {
        client = ApiClient.createRestClient(timeoutSeconds)
    }

    suspend fun fetchHealth(baseUrl: String): Result<HealthStatus> = executeGet(baseUrl, "/health") { body ->
        val json = JSONObject(body)
        HealthStatus(
            status = json.optString("status", "unknown"),
            phase = json.optString("phase", ""),
            service = json.optString("service", ""),
            timestamp = json.optString("timestamp", ""),
            modelStatus = json.optString("model_status", "UNKNOWN"),
            storageStatus = json.optString("storage_status", "UNKNOWN"),
            device = json.optString("device", "cpu"),
        )
    }

    suspend fun fetchSystemStatus(baseUrl: String): Result<SystemStatusResponse> =
        executeGet(baseUrl, "/api/system/status") { body ->
            val json = JSONObject(body)
            SystemStatusResponse(
                status = json.optString("status", "unknown"),
                phase = json.optString("phase", ""),
                statusIndicator = json.optString("status_indicator", "UNKNOWN"),
                device = json.optString("device", "cpu"),
                precision = json.optString("precision", "fp32"),
                enhancementEnabled = json.optBoolean("enhancement_enabled", true),
                lanMode = json.optBoolean("lan_mode", false),
                tokenRequired = json.optBoolean("token_required", false),
                tokenConfigured = json.optBoolean("token_configured", false),
                model = parseModelStatus(json.getJSONObject("model")),
                camera = parseCameraStatus(json.getJSONObject("camera")),
                performance = parsePerformance(json.getJSONObject("performance")),
            )
        }

    suspend fun fetchModelStatus(baseUrl: String): Result<ModelStatusInfo> =
        executeGet(baseUrl, "/api/model/status") { body ->
            parseModelStatus(JSONObject(body))
        }

    suspend fun fetchCameraStatus(baseUrl: String): Result<CameraStatusInfo> =
        executeGet(baseUrl, "/api/camera/status") { body ->
            parseCameraStatus(JSONObject(body))
        }

    suspend fun startPushSession(
        baseUrl: String,
        apiToken: String,
        targetFps: Int,
        enhancementEnabled: Boolean,
    ): Result<CameraStatusInfo> {
        val payload = JSONObject().apply {
            put("source_type", "push")
            put("source", "android_camerax")
            put("loop", false)
            put("target_fps", targetFps.coerceIn(1, 60))
            put("enhancement_enabled", enhancementEnabled)
        }
        return executePostJson(baseUrl, "/api/camera/start", payload, apiToken) { body ->
            parseCameraStatus(JSONObject(body))
        }
    }

    suspend fun stopCameraSession(baseUrl: String, apiToken: String): Result<CameraStatusInfo> {
        return executePostJson(baseUrl, "/api/camera/stop", JSONObject(), apiToken) { body ->
            parseCameraStatus(JSONObject(body))
        }
    }

    suspend fun updateEnhancementConfig(
        baseUrl: String,
        apiToken: String,
        enhancementEnabled: Boolean,
    ): Result<ModelStatusInfo> {
        val payload = JSONObject().apply {
            put("enhancement_enabled", enhancementEnabled)
        }
        return executePostJson(baseUrl, "/api/processing/config", payload, apiToken) { body ->
            parseModelStatus(JSONObject(body))
        }
    }

    suspend fun uploadFrame(
        baseUrl: String,
        apiToken: String,
        jpegBytes: ByteArray,
        sync: Boolean = false,
    ): Result<FrameUploadResponse> = withContext(Dispatchers.IO) {
        if (jpegBytes.isEmpty()) {
            return@withContext Result.failure(IllegalArgumentException("Cannot upload empty JPEG payload."))
        }
        val url = "${baseUrl.trimEnd('/')}/api/frames?sync=$sync"
        val reqBuilder = Request.Builder()
            .url(url)
            .post(jpegBytes.toRequestBody(JPEG_MEDIA_TYPE))
        if (apiToken.isNotBlank()) {
            reqBuilder.header("X-API-Token", apiToken.trim())
        }
        executeCall(reqBuilder.build(), apiToken) { body ->
            val json = JSONObject(body)
            FrameUploadResponse(
                accepted = json.optBoolean("accepted", false),
                frameSeq = json.optInt("frame_seq", 0),
                statusIndicator = json.optString("status_indicator", "UNKNOWN"),
                enhancementApplied = json.optBoolean("enhancement_applied", false),
                decodeMs = json.optNullableDouble("decode_ms"),
                inferenceMs = json.optNullableDouble("inference_ms"),
                totalLatencyMs = json.optNullableDouble("total_latency_ms"),
                warning = json.optNullableString("warning"),
            )
        }
    }

    private suspend fun <T> executeGet(
        baseUrl: String,
        path: String,
        parser: (String) -> T,
    ): Result<T> = withContext(Dispatchers.IO) {
        val request = Request.Builder()
            .url("${baseUrl.trimEnd('/')}$path")
            .get()
            .build()
        executeCall(request, "", parser)
    }

    private suspend fun <T> executePostJson(
        baseUrl: String,
        path: String,
        payload: JSONObject,
        apiToken: String,
        parser: (String) -> T,
    ): Result<T> = withContext(Dispatchers.IO) {
        val builder = Request.Builder()
            .url("${baseUrl.trimEnd('/')}$path")
            .post(payload.toString().toRequestBody(JSON_MEDIA_TYPE))
        if (apiToken.isNotBlank()) {
            builder.header("X-API-Token", apiToken.trim())
        }
        executeCall(builder.build(), apiToken, parser)
    }

    private fun <T> executeCall(
        request: Request,
        secretToRedact: String,
        parser: (String) -> T,
    ): Result<T> {
        return try {
            client.newCall(request).execute().use { response ->
                val rawBody = response.body?.string().orEmpty()
                if (response.code == 401 || response.code == 403) {
                    return Result.failure(
                        ApiAuthException("Authentication failed (${response.code}). Check the LAN API token in Settings."),
                    )
                }
                if (!response.isSuccessful) {
                    val detail = extractErrorDetail(rawBody, response.code)
                    return Result.failure(ApiHttpException(response.code, SafeLogger.redact(detail, secretToRedact)))
                }
                Result.success(parser(rawBody))
            }
        } catch (exc: SocketTimeoutException) {
            Result.failure(IOException("Connection timed out. Ensure laptop and phone share the same local Wi-Fi.", exc))
        } catch (exc: ConnectException) {
            Result.failure(IOException("Laptop backend is unreachable. Verify server is running and port 8000 firewall rule is open.", exc))
        } catch (exc: UnknownHostException) {
            Result.failure(IOException("Unknown server host. Check the laptop IP address in Settings.", exc))
        } catch (exc: Exception) {
            SafeLogger.e("HTTP error on ${request.url.encodedPath}", exc, secretToRedact)
            Result.failure(IOException(SafeLogger.redact(exc.message ?: "Network request failed.", secretToRedact), exc))
        }
    }

    private fun extractErrorDetail(rawBody: String, statusCode: Int): String {
        return runCatching {
            val detail = JSONObject(rawBody).optString("detail", "")
            if (detail.isNotBlank()) detail else "Server returned HTTP $statusCode."
        }.getOrDefault("Server returned HTTP $statusCode.")
    }

    private fun parseModelStatus(json: JSONObject): ModelStatusInfo {
        return ModelStatusInfo(
            modelStatus = json.optString("model_status", "NOT_TRAINED"),
            statusIndicator = json.optString("status_indicator", "MODEL NOT READY"),
            modelName = json.optString("model_name", "SmokeNet-Lite"),
            trained = json.optBoolean("trained", false),
            loaded = json.optBoolean("loaded", false),
            checkpointLoadedOnce = json.optBoolean("checkpoint_loaded_once", false),
            loadCount = json.optInt("load_count", 0),
            epoch = if (json.isNull("epoch")) null else json.optInt("epoch"),
            totalParameters = if (json.isNull("total_parameters")) null else json.optLong("total_parameters"),
            parameterSizeMb = json.optNullableDouble("parameter_size_mb"),
            device = json.optString("device", "cpu"),
            precision = json.optString("precision", "fp32"),
            enhancementEnabled = json.optBoolean("enhancement_enabled", true),
            lastGpuError = json.optNullableString("last_gpu_error"),
            message = json.optString("message", ""),
        )
    }

    private fun parseCameraStatus(json: JSONObject): CameraStatusInfo {
        return CameraStatusInfo(
            cameraStatus = json.optString("camera_status", "NOT_CONNECTED"),
            statusIndicator = json.optString("status_indicator", "CAMERA DISCONNECTED"),
            connected = json.optBoolean("connected", false),
            active = json.optBoolean("active", false),
            sourceType = json.optNullableString("source_type"),
            source = json.optNullableString("source"),
            queueSize = json.optInt("queue_size", 0),
            maxFrameQueue = json.optInt("max_frame_queue", 2),
            droppedFrames = json.optInt("dropped_frames", 0),
            framesReceived = json.optInt("frames_received", 0),
            framesProcessed = json.optInt("frames_processed", 0),
            lastError = json.optNullableString("last_error"),
            message = json.optString("message", ""),
        )
    }

    private fun parsePerformance(json: JSONObject): PerformanceMetrics {
        return PerformanceMetrics(
            captureMs = json.optNullableDouble("capture_ms"),
            decodeMs = json.optNullableDouble("decode_ms"),
            preprocessMs = json.optNullableDouble("preprocess_ms"),
            inferenceMs = json.optNullableDouble("inference_ms"),
            postprocessMs = json.optNullableDouble("postprocess_ms"),
            totalLatencyMs = json.optNullableDouble("total_latency_ms"),
            cameraFps = json.optNullableDouble("camera_fps"),
            inferenceFps = json.optNullableDouble("inference_fps"),
            outputStreamFps = json.optNullableDouble("output_stream_fps"),
            framesReceived = json.optInt("frames_received", 0),
            framesProcessed = json.optInt("frames_processed", 0),
            framesDropped = json.optInt("frames_dropped", 0),
            gpuAllocatedMb = json.optNullableDouble("gpu_allocated_mb"),
            gpuFreeMb = json.optNullableDouble("gpu_free_mb"),
            cpuRamRssMb = json.optNullableDouble("cpu_ram_rss_mb"),
        )
    }

    private companion object {
        val JSON_MEDIA_TYPE = "application/json; charset=utf-8".toMediaType()
        val JPEG_MEDIA_TYPE = "image/jpeg".toMediaType()
    }
}

private fun JSONObject.optNullableDouble(key: String): Double? =
    if (!has(key) || isNull(key)) null else optDouble(key)

private fun JSONObject.optNullableString(key: String): String? =
    if (!has(key) || isNull(key)) null else optString(key).takeIf { it.isNotEmpty() }
