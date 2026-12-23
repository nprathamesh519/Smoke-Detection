package com.smokesystem.mobile

import com.smokesystem.mobile.model.ConnectionState
import com.smokesystem.mobile.model.ServerSettings
import com.smokesystem.mobile.network.ApiAuthException
import com.smokesystem.mobile.network.ApiService
import com.smokesystem.mobile.network.ConnectionManager
import com.smokesystem.mobile.network.NetworkAvailabilityChecker
import com.smokesystem.mobile.utils.SafeLogger
import kotlinx.coroutines.test.runTest
import okhttp3.mockwebserver.MockResponse
import okhttp3.mockwebserver.MockWebServer
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test

class ApiAndAuthTest {
    private lateinit var server: MockWebServer
    private lateinit var apiService: ApiService

    @Before
    fun setup() {
        server = MockWebServer()
        server.start()
        apiService = ApiService()
    }

    @After
    fun teardown() {
        server.shutdown()
    }

    private fun baseUrl(): String = server.url("/").toString().trimEnd('/')

    @Test
    fun handshakeSucceedsWhenHealthSystemAndModelReady() = runTest {
        server.enqueue(MockResponse().setResponseCode(200).setBody("""{"status":"ok","phase":"Phase 6","service":"Smoke","timestamp":"now","model_status":"TRAINED","storage_status":"UNAVAILABLE","device":"cuda"}"""))
        server.enqueue(MockResponse().setResponseCode(200).setBody("""
            {
              "status":"ok","phase":"Phase 6","status_indicator":"MODEL READY","device":"cuda","precision":"fp32",
              "enhancement_enabled":true,"lan_mode":true,"token_required":true,"token_configured":true,
              "model":{"model_status":"TRAINED","status_indicator":"MODEL READY","model_name":"SmokeNet-Lite","trained":true,"loaded":true,"checkpoint_loaded_once":true,"load_count":1,"epoch":21,"total_parameters":1135611,"parameter_size_mb":4.332,"device":"cuda","precision":"fp32","enhancement_enabled":true,"last_gpu_error":null,"message":"ok"},
              "camera":{"camera_status":"NOT_CONNECTED","status_indicator":"CAMERA DISCONNECTED","connected":false,"active":false,"source_type":null,"source":null,"queue_size":0,"max_frame_queue":2,"dropped_frames":0,"frames_received":0,"frames_processed":0,"last_error":null,"message":"idle"},
              "performance":{"capture_ms":null,"decode_ms":null,"preprocess_ms":null,"inference_ms":null,"postprocess_ms":null,"total_latency_ms":null,"camera_fps":null,"inference_fps":null,"output_stream_fps":null,"frames_received":0,"frames_processed":0,"frames_dropped":0,"gpu_allocated_mb":4.36,"gpu_free_mb":3184.0,"cpu_ram_rss_mb":700.0}
            }
        """.trimIndent()))
        server.enqueue(MockResponse().setResponseCode(200).setBody("""{"model_status":"TRAINED","status_indicator":"MODEL READY","model_name":"SmokeNet-Lite","trained":true,"loaded":true,"checkpoint_loaded_once":true,"load_count":1,"epoch":21,"total_parameters":1135611,"parameter_size_mb":4.332,"device":"cuda","precision":"fp32","enhancement_enabled":true,"last_gpu_error":null,"message":"ok"}"""))

        val checker = object : NetworkAvailabilityChecker {
            override fun isNetworkConnected(): Boolean = true
        }
        val mgr = ConnectionManager(apiService, checker)
        val settings = ServerSettings(serverIp = server.hostName, port = server.port)
        val res = mgr.connectAndVerify(settings, apiToken = "secret_lan_token_123")

        assertEquals(ConnectionState.CONNECTED, res.connectionState)
        assertTrue(res.modelStatus?.loaded == true)
    }

    @Test
    fun frameUploadAttachesTokenHeaderAndHandles401Rejection() = runTest {
        val secret = "lan_secret_987654"
        server.enqueue(MockResponse().setResponseCode(200).setBody("""{"accepted":true,"frame_seq":7,"status_indicator":"PROCESSING","enhancement_applied":false,"decode_ms":null,"inference_ms":null,"total_latency_ms":null,"warning":null}"""))
        val okRes = apiService.uploadFrame(baseUrl(), secret, byteArrayOf(0xFF.toByte(), 0xD8.toByte(), 0xFF.toByte(), 0xD9.toByte()))
        assertTrue(okRes.isSuccess)
        assertEquals(7, okRes.getOrThrow().frameSeq)

        val recorded = server.takeRequest()
        assertEquals("/api/frames?sync=false", recorded.path)
        assertEquals(secret, recorded.getHeader("X-API-Token"))
        assertTrue(recorded.getHeader("Content-Type")?.startsWith("image/jpeg") == true)

        server.enqueue(MockResponse().setResponseCode(401).setBody("""{"detail":"Unauthorized"}"""))
        val failRes = apiService.uploadFrame(baseUrl(), "bad_token", byteArrayOf(0xFF.toByte(), 0xD8.toByte(), 0xFF.toByte(), 0xD9.toByte()))
        assertTrue(failRes.isFailure)
        assertTrue(failRes.exceptionOrNull() is ApiAuthException)
        assertFalse(SafeLogger.redact("Failed token=$secret", secret).contains(secret))
    }
}
