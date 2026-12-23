package com.smokesystem.mobile

import com.smokesystem.mobile.camera.FrameConverter
import com.smokesystem.mobile.model.ConnectionState
import com.smokesystem.mobile.model.ServerSettings
import com.smokesystem.mobile.network.ApiService
import com.smokesystem.mobile.network.NetworkAvailabilityChecker
import com.smokesystem.mobile.repository.SmokeRepository
import com.smokesystem.mobile.utils.InMemoryCredentialStore
import kotlinx.coroutines.delay
import kotlinx.coroutines.test.runTest
import okhttp3.mockwebserver.MockResponse
import okhttp3.mockwebserver.MockWebServer
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test
import java.nio.ByteBuffer

class RepositorySessionTest {
    private lateinit var server: MockWebServer

    @Before
    fun setup() {
        server = MockWebServer()
        server.start()
    }

    @After
    fun teardown() {
        server.shutdown()
    }

    @Test
    fun credentialStoreMasksSavedTokenAndSessionStartStopCleansUp() = runTest {
        val store = InMemoryCredentialStore(
            initialToken = "secret_token_abc",
            initialSettings = ServerSettings(serverIp = server.hostName, port = server.port),
        )
        assertTrue(store.hasApiToken())
        assertFalse(store.maskedTokenStatus().contains("secret_token_abc"))

        val checker = object : NetworkAvailabilityChecker {
            override fun isNetworkConnected(): Boolean = true
        }
        val repo = SmokeRepository(store = store, networkChecker = checker, apiService = ApiService())

        // Connect handshake responses
        server.enqueue(MockResponse().setResponseCode(200).setBody("""{"status":"ok","phase":"Phase 6","service":"Smoke","timestamp":"now","model_status":"TRAINED","storage_status":"UNAVAILABLE","device":"cuda"}"""))
        server.enqueue(MockResponse().setResponseCode(200).setBody("""
            {
              "status":"ok","phase":"Phase 6","status_indicator":"MODEL READY","device":"cuda","precision":"fp32",
              "enhancement_enabled":true,"lan_mode":false,"token_required":false,"token_configured":false,
              "model":{"model_status":"TRAINED","status_indicator":"MODEL READY","model_name":"SmokeNet-Lite","trained":true,"loaded":true,"checkpoint_loaded_once":true,"load_count":1,"epoch":21,"total_parameters":1135611,"parameter_size_mb":4.332,"device":"cuda","precision":"fp32","enhancement_enabled":true,"last_gpu_error":null,"message":"ok"},
              "camera":{"camera_status":"NOT_CONNECTED","status_indicator":"CAMERA DISCONNECTED","connected":false,"active":false,"source_type":null,"source":null,"queue_size":0,"max_frame_queue":2,"dropped_frames":0,"frames_received":0,"frames_processed":0,"last_error":null,"message":"idle"},
              "performance":{"capture_ms":null,"decode_ms":null,"preprocess_ms":null,"inference_ms":null,"postprocess_ms":null,"total_latency_ms":null,"camera_fps":null,"inference_fps":null,"output_stream_fps":null,"frames_received":0,"frames_processed":0,"frames_dropped":0,"gpu_allocated_mb":4.36,"gpu_free_mb":3184.0,"cpu_ram_rss_mb":700.0}
            }
        """.trimIndent()))
        server.enqueue(MockResponse().setResponseCode(200).setBody("""{"model_status":"TRAINED","status_indicator":"MODEL READY","model_name":"SmokeNet-Lite","trained":true,"loaded":true,"checkpoint_loaded_once":true,"load_count":1,"epoch":21,"total_parameters":1135611,"parameter_size_mb":4.332,"device":"cuda","precision":"fp32","enhancement_enabled":true,"last_gpu_error":null,"message":"ok"}"""))
        // Start push camera + frame + stop responses
        server.enqueue(MockResponse().setResponseCode(200).setBody("""{"camera_status":"CONNECTED","status_indicator":"PROCESSING","connected":true,"active":true,"source_type":"push","source":"android_camerax","queue_size":0,"max_frame_queue":2,"dropped_frames":0,"frames_received":0,"frames_processed":0,"last_error":null,"message":"active"}"""))
        server.enqueue(MockResponse().setResponseCode(200).setBody("""{"accepted":true,"frame_seq":1,"status_indicator":"PROCESSING","enhancement_applied":false,"decode_ms":null,"inference_ms":null,"total_latency_ms":null,"warning":null}"""))
        server.enqueue(MockResponse().setResponseCode(200).setBody("""{"camera_status":"NOT_CONNECTED","status_indicator":"CAMERA DISCONNECTED","connected":false,"active":false,"source_type":"push","source":"android_camerax","queue_size":0,"max_frame_queue":2,"dropped_frames":0,"frames_received":1,"frames_processed":1,"last_error":null,"message":"stopped"}"""))

        assertEquals(ConnectionState.CONNECTED, repo.connectToLaptop())
        assertTrue(repo.startPushStreamingSession().isSuccess)
        repo.enqueueCapturedJpeg(byteArrayOf(0xFF.toByte(), 0xD8.toByte(), 0x11, 0xFF.toByte(), 0xD9.toByte()))
        delay(200)
        // Stop twice verifies idempotency
        repo.stopStreamingSession()
        repo.stopStreamingSession()
        assertFalse(repo.uiState.value.telemetry.streamingActive)
        repo.shutdown()
    }

    @Test
    fun yuvPackingHandlesRowStridePaddingCorrectly() {
        val w = 4
        val h = 4
        val yBuf = ByteBuffer.allocate(24) // rowStride = 6 (> width 4)
        for (r in 0 until h) {
            yBuf.position(r * 6)
            for (c in 0 until w) yBuf.put((10 + r * w + c).toByte())
        }
        val uBuf = ByteBuffer.allocate(8)
        val vBuf = ByteBuffer.allocate(8)
        for (i in 0 until 8) {
            uBuf.put(100.toByte())
            vBuf.put(200.toByte())
        }
        val nv21 = FrameConverter.packYuv420ToNv21(
            width = w,
            height = h,
            yBuffer = yBuf,
            uBuffer = uBuf,
            vBuffer = vBuf,
            yRowStride = 6,
            uvRowStride = 4,
            uvPixelStride = 2,
        )
        assertEquals(w * h + (w * h) / 2, nv21.size)
        assertEquals(10.toByte(), nv21[0])
        assertEquals(14.toByte(), nv21[4])
        assertEquals(200.toByte(), nv21[w * h]) // NV21 V first
        assertEquals(100.toByte(), nv21[w * h + 1]) // NV21 U second
    }
}
