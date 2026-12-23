package com.smokesystem.mobile.network

import java.io.BufferedInputStream
import java.io.ByteArrayOutputStream
import java.io.IOException
import java.io.InputStream

/**
 * Streaming multipart/x-mixed-replace MJPEG parser that handles both Content-Length headers
 * and raw JPEG SOI (FF D8) / EOI (FF D9) boundaries while bounding buffer size.
 */
object MjpegParser {
    private const val MAX_FRAME_BYTES = 10 * 1024 * 1024

    fun isValidJpeg(bytes: ByteArray): Boolean {
        if (bytes.size < 4) return false
        return bytes[0] == 0xFF.toByte() &&
            bytes[1] == 0xD8.toByte() &&
            bytes[bytes.size - 2] == 0xFF.toByte() &&
            bytes[bytes.size - 1] == 0xD9.toByte()
    }

    /**
     * Read multipart JPEG frames from [inputStream] until EOF or [shouldStop] returns true.
     * Invokes [onInvalidFrame] for corrupted parts without throwing or keeping stale memory.
     */
    fun readFrames(
        inputStream: InputStream,
        shouldStop: () -> Boolean = { false },
        onInvalidFrame: () -> Unit = {},
        onFrame: (ByteArray) -> Unit,
    ) {
        val stream = BufferedInputStream(inputStream, 64 * 1024)
        while (!shouldStop()) {
            val contentLength = readPartHeadersForContentLength(stream) ?: break
            val frameBytes = if (contentLength > 0) {
                if (contentLength > MAX_FRAME_BYTES) {
                    onInvalidFrame()
                    skipExact(stream, contentLength.toLong())
                    continue
                }
                readExactBytes(stream, contentLength) ?: break
            } else {
                readJpegByMarkers(stream) ?: break
            }

            if (isValidJpeg(frameBytes)) {
                onFrame(frameBytes)
            } else {
                onInvalidFrame()
            }
        }
    }

    private fun readPartHeadersForContentLength(stream: BufferedInputStream): Int? {
        var contentLength = -1
        var sawContentTypeOrBoundary = false
        while (true) {
            val line = readAsciiLine(stream) ?: return null
            if (line.isEmpty()) {
                if (sawContentTypeOrBoundary || contentLength > 0) {
                    return contentLength
                }
                continue
            }
            if (line.startsWith("--")) {
                sawContentTypeOrBoundary = true
                continue
            }
            if (line.startsWith("Content-Type:", ignoreCase = true)) {
                sawContentTypeOrBoundary = true
                continue
            }
            if (line.startsWith("Content-Length:", ignoreCase = true)) {
                contentLength = line.substringAfter(":").trim().toIntOrNull() ?: -1
                sawContentTypeOrBoundary = true
            }
        }
    }

    private fun readAsciiLine(stream: BufferedInputStream): String? {
        val sb = StringBuilder()
        var b = stream.read()
        if (b == -1) return null
        while (b != -1) {
            if (b == '\n'.code) break
            if (b != '\r'.code) {
                sb.append(b.toChar())
                if (sb.length > 2048) return ""
            }
            b = stream.read()
        }
        return sb.toString()
    }

    private fun readExactBytes(stream: BufferedInputStream, length: Int): ByteArray? {
        val buf = ByteArray(length)
        var offset = 0
        while (offset < length) {
            val read = stream.read(buf, offset, length - offset)
            if (read == -1) return null
            offset += read
        }
        return buf
    }

    private fun skipExact(stream: BufferedInputStream, length: Long) {
        var remaining = length
        val scratch = ByteArray(8192)
        while (remaining > 0) {
            val toRead = minOf(remaining, scratch.size.toLong()).toInt()
            val n = stream.read(scratch, 0, toRead)
            if (n <= 0) break
            remaining -= n
        }
    }

    private fun readJpegByMarkers(stream: BufferedInputStream): ByteArray? {
        // Scan for SOI 0xFF 0xD8
        var prev = stream.read()
        var curr = stream.read()
        while (prev != -1 && curr != -1) {
            if (prev == 0xFF && curr == 0xD8) break
            prev = curr
            curr = stream.read()
        }
        if (prev == -1 || curr == -1) return null

        val out = ByteArrayOutputStream(32 * 1024)
        out.write(0xFF)
        out.write(0xD8)

        prev = -1
        while (out.size() < MAX_FRAME_BYTES) {
            val next = stream.read()
            if (next == -1) return null
            out.write(next)
            if (prev == 0xFF && next == 0xD9) {
                return out.toByteArray()
            }
            prev = next
        }
        throw IOException("MJPEG frame exceeded MAX_FRAME_BYTES without EOI marker")
    }
}
