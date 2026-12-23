package com.smokesystem.mobile.camera

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.ImageFormat
import android.graphics.Matrix
import android.graphics.Rect
import android.graphics.YuvImage
import androidx.camera.core.ImageProxy
import com.smokesystem.mobile.utils.NetworkValidator
import java.io.ByteArrayOutputStream
import java.nio.ByteBuffer

/**
 * Converts CameraX YUV_420_888 ImageProxy planes into orientation-corrected JPEG bytes,
 * guaranteeing every ImageProxy is closed after processing.
 */
object FrameConverter {
    /**
     * Pure-Kotlin helper that packs Y, U, V buffers with arbitrary rowStride/pixelStride into contiguous NV21.
     */
    fun packYuv420ToNv21(
        width: Int,
        height: Int,
        yBuffer: ByteBuffer,
        uBuffer: ByteBuffer,
        vBuffer: ByteBuffer,
        yRowStride: Int,
        uvRowStride: Int,
        uvPixelStride: Int,
    ): ByteArray {
        val nv21 = ByteArray(width * height + (width * height) / 2)
        var pos = 0

        // Copy Y plane row by row
        val yDup = yBuffer.duplicate()
        yDup.rewind()
        if (yRowStride == width) {
            yDup.get(nv21, 0, width * height)
            pos = width * height
        } else {
            val rowBuf = ByteArray(yRowStride)
            for (row in 0 until height) {
                yDup.position(row * yRowStride)
                val remaining = minOf(yRowStride, yDup.remaining())
                yDup.get(rowBuf, 0, remaining)
                System.arraycopy(rowBuf, 0, nv21, pos, width)
                pos += width
            }
        }

        // Interleave VU pairs for NV21 (V first, then U)
        val chromaHeight = height / 2
        val chromaWidth = width / 2
        val uDup = uBuffer.duplicate()
        val vDup = vBuffer.duplicate()
        uDup.rewind()
        vDup.rewind()

        for (row in 0 until chromaHeight) {
            val rowStart = row * uvRowStride
            for (col in 0 until chromaWidth) {
                val offset = rowStart + col * uvPixelStride
                nv21[pos++] = if (offset < vDup.limit()) vDup.get(offset) else 0
                nv21[pos++] = if (offset < uDup.limit()) uDup.get(offset) else 0
            }
        }
        return nv21
    }

    fun imageProxyToJpeg(
        image: ImageProxy,
        jpegQuality: Int = 80,
        mirrorHorizontally: Boolean = false,
    ): ByteArray? {
        val quality = NetworkValidator.clampJpegQuality(jpegQuality)
        return try {
            if (image.format != ImageFormat.YUV_420_888 || image.planes.size < 3) {
                return null
            }
            val width = image.width
            val height = image.height
            val nv21 = packYuv420ToNv21(
                width = width,
                height = height,
                yBuffer = image.planes[0].buffer,
                uBuffer = image.planes[1].buffer,
                vBuffer = image.planes[2].buffer,
                yRowStride = image.planes[0].rowStride,
                uvRowStride = image.planes[1].rowStride,
                uvPixelStride = image.planes[1].pixelStride,
            )
            val rotation = image.imageInfo.rotationDegrees

            val rawJpegOut = ByteArrayOutputStream(width * height / 4)
            YuvImage(nv21, ImageFormat.NV21, width, height, null)
                .compressToJpeg(Rect(0, 0, width, height), quality, rawJpegOut)
            val rawJpeg = rawJpegOut.toByteArray()

            if (rotation == 0 && !mirrorHorizontally) {
                return rawJpeg
            }

            // Apply sensor rotation and optional front-camera horizontal flip
            val decoded = BitmapFactory.decodeByteArray(rawJpeg, 0, rawJpeg.size) ?: return rawJpeg
            var transformed: Bitmap? = null
            try {
                val matrix = Matrix().apply {
                    if (rotation != 0) postRotate(rotation.toFloat())
                    if (mirrorHorizontally) postScale(-1f, 1f)
                }
                transformed = Bitmap.createBitmap(decoded, 0, 0, decoded.width, decoded.height, matrix, true)
                val finalOut = ByteArrayOutputStream(rawJpeg.size)
                transformed.compress(Bitmap.CompressFormat.JPEG, quality, finalOut)
                finalOut.toByteArray()
            } finally {
                if (transformed != null && transformed != decoded) {
                    transformed.recycle()
                }
                decoded.recycle()
            }
        } finally {
            image.close()
        }
    }
}
