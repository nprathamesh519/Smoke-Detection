package com.smokesystem.mobile.camera

import android.content.Context
import android.util.Size
import androidx.camera.core.Camera
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.Preview
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import androidx.lifecycle.LifecycleOwner
import com.smokesystem.mobile.model.CameraResolutionPreset
import com.smokesystem.mobile.utils.NetworkValidator
import com.smokesystem.mobile.utils.SafeLogger
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors

/**
 * Lifecycle-aware CameraX manager with bounded KEEP_ONLY_LATEST ImageAnalysis,
 * front/rear switching, flash torch toggle, and rate-controlled JPEG capture.
 */
class CameraManager(context: Context) {
    private val appContext = context.applicationContext
    private var analysisExecutor: ExecutorService = Executors.newSingleThreadExecutor()
    private var cameraProvider: ProcessCameraProvider? = null
    private var activeCamera: Camera? = null

    @Volatile
    private var isCapturing: Boolean = false

    @Volatile
    private var uploadFps: Int = 10

    @Volatile
    private var jpegQuality: Int = 80

    @Volatile
    private var lastCapturedNs: Long = 0L

    private var lensFacing: Int = CameraSelector.LENS_FACING_BACK
    private var flashEnabled: Boolean = false
    private var resolutionPreset: CameraResolutionPreset = CameraResolutionPreset.HD_720P

    private val captureTimestampsNs = ArrayDeque<Long>(30)

    fun bindCamera(
        lifecycleOwner: LifecycleOwner,
        previewView: PreviewView?,
        resolution: CameraResolutionPreset,
        initialLensFacing: Int = lensFacing,
        onHasFlashChanged: (Boolean) -> Unit = {},
        onCaptureFpsUpdated: (Double) -> Unit = {},
        onJpegFrameCaptured: (ByteArray) -> Unit,
        onCameraError: (String) -> Unit,
    ) {
        resolutionPreset = resolution
        lensFacing = initialLensFacing
        if (analysisExecutor.isShutdown) {
            analysisExecutor = Executors.newSingleThreadExecutor()
        }

        val providerFuture = ProcessCameraProvider.getInstance(appContext)
        providerFuture.addListener(
            {
                try {
                    val provider = providerFuture.get()
                    cameraProvider = provider
                    provider.unbindAll()

                    val targetSize = Size(resolutionPreset.width, resolutionPreset.height)
                    val selector = ResolutionSelector.Builder()
                        .setResolutionStrategy(
                            ResolutionStrategy(
                                targetSize,
                                ResolutionStrategy.FALLBACK_RULE_CLOSEST_HIGHER_THEN_LOWER,
                            ),
                        )
                        .build()

                    val preview = previewView?.let { pv ->
                        Preview.Builder()
                            .setResolutionSelector(selector)
                            .build()
                            .also { it.surfaceProvider = pv.surfaceProvider }
                    }

                    val analysis = ImageAnalysis.Builder()
                        .setResolutionSelector(selector)
                        .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                        .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_YUV_420_888)
                        .build()

                    analysis.setAnalyzer(analysisExecutor) { imageProxy ->
                        if (!isCapturing) {
                            imageProxy.close()
                            return@setAnalyzer
                        }
                        val nowNs = System.nanoTime()
                        val minIntervalNs = 1_000_000_000L / NetworkValidator.clampUploadFps(uploadFps)
                        if (nowNs - lastCapturedNs < minIntervalNs) {
                            imageProxy.close()
                            return@setAnalyzer
                        }
                        lastCapturedNs = nowNs

                        val jpeg = FrameConverter.imageProxyToJpeg(
                            image = imageProxy,
                            jpegQuality = jpegQuality,
                            mirrorHorizontally = (lensFacing == CameraSelector.LENS_FACING_FRONT),
                        )
                        if (jpeg != null && isCapturing) {
                            val fps = recordCaptureFps(nowNs)
                            onCaptureFpsUpdated(fps)
                            onJpegFrameCaptured(jpeg)
                        }
                    }

                    val cameraSelector = CameraSelector.Builder()
                        .requireLensFacing(lensFacing)
                        .build()

                    val bound = if (preview != null) {
                        provider.bindToLifecycle(
                            lifecycleOwner,
                            cameraSelector,
                            preview,
                            analysis,
                        )
                    } else {
                        provider.bindToLifecycle(
                            lifecycleOwner,
                            cameraSelector,
                            analysis,
                        )
                    }
                    activeCamera = bound
                    val supportsFlash = bound.cameraInfo.hasFlashUnit()
                    onHasFlashChanged(supportsFlash)
                    if (!supportsFlash) {
                        flashEnabled = false
                    } else if (flashEnabled) {
                        bound.cameraControl.enableTorch(true)
                    }
                } catch (exc: Exception) {
                    SafeLogger.e("CameraX binding failed", exc)
                    onCameraError(exc.message ?: "Unable to open device camera.")
                }
            },
            ContextCompat.getMainExecutor(appContext),
        )
    }

    fun startFrameCapture(targetFps: Int, quality: Int) {
        uploadFps = NetworkValidator.clampUploadFps(targetFps)
        jpegQuality = NetworkValidator.clampJpegQuality(quality)
        lastCapturedNs = 0L
        synchronized(captureTimestampsNs) { captureTimestampsNs.clear() }
        isCapturing = true
    }

    fun updateStreamTuning(targetFps: Int, quality: Int) {
        uploadFps = NetworkValidator.clampUploadFps(targetFps)
        jpegQuality = NetworkValidator.clampJpegQuality(quality)
    }

    fun stopFrameCapture() {
        isCapturing = false
        setFlashEnabled(false)
    }

    fun toggleLensFacing(): Int {
        lensFacing = if (lensFacing == CameraSelector.LENS_FACING_BACK) {
            CameraSelector.LENS_FACING_FRONT
        } else {
            CameraSelector.LENS_FACING_BACK
        }
        flashEnabled = false
        return lensFacing
    }

    fun setFlashEnabled(enabled: Boolean): Boolean {
        val cam = activeCamera ?: return false
        if (!cam.cameraInfo.hasFlashUnit()) {
            flashEnabled = false
            return false
        }
        flashEnabled = enabled
        cam.cameraControl.enableTorch(enabled)
        return flashEnabled
    }

    fun unbind() {
        isCapturing = false
        setFlashEnabled(false)
        activeCamera = null
        runCatching { cameraProvider?.unbindAll() }
    }

    fun release() {
        unbind()
        if (!analysisExecutor.isShutdown) {
            analysisExecutor.shutdownNow()
        }
    }

    private fun recordCaptureFps(nowNs: Long): Double {
        synchronized(captureTimestampsNs) {
            captureTimestampsNs.addLast(nowNs)
            if (captureTimestampsNs.size > 30) {
                captureTimestampsNs.removeFirst()
            }
            if (captureTimestampsNs.size < 2) return 0.0
            val span = (captureTimestampsNs.last() - captureTimestampsNs.first()) / 1_000_000_000.0
            return if (span > 0.0) (captureTimestampsNs.size - 1) / span else 0.0
        }
    }
}
