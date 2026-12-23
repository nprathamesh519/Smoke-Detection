package com.smokesystem.mobile

import com.smokesystem.mobile.network.MjpegParser
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.ByteArrayInputStream
import java.io.ByteArrayOutputStream

class MjpegParserTest {
    @Test
    fun parsesContentLengthMultipartJpegsAndSkipsCorruptParts() {
        val validJpeg1 = byteArrayOf(0xFF.toByte(), 0xD8.toByte(), 0x11, 0x22, 0xFF.toByte(), 0xD9.toByte())
        val corruptPart = byteArrayOf(0x00, 0x01, 0x02, 0x03)
        val validJpeg2 = byteArrayOf(0xFF.toByte(), 0xD8.toByte(), 0x33, 0x44, 0x55, 0xFF.toByte(), 0xD9.toByte())

        val payload = ByteArrayOutputStream().apply {
            fun writePart(bytes: ByteArray) {
                write("--frame\r\nContent-Type: image/jpeg\r\nContent-Length: ${bytes.size}\r\n\r\n".toByteArray())
                write(bytes)
                write("\r\n".toByteArray())
            }
            writePart(validJpeg1)
            writePart(corruptPart)
            writePart(validJpeg2)
        }.toByteArray()

        val decoded = mutableListOf<ByteArray>()
        var invalidCount = 0
        MjpegParser.readFrames(
            inputStream = ByteArrayInputStream(payload),
            onInvalidFrame = { invalidCount += 1 },
            onFrame = { decoded.add(it) },
        )

        assertEquals(2, decoded.size)
        assertEquals(1, invalidCount)
        assertArrayEquals(validJpeg1, decoded[0])
        assertArrayEquals(validJpeg2, decoded[1])
    }

    @Test
    fun validatesJpegMarkersProperly() {
        assertTrue(MjpegParser.isValidJpeg(byteArrayOf(0xFF.toByte(), 0xD8.toByte(), 0x01, 0xFF.toByte(), 0xD9.toByte())))
        assertFalse(MjpegParser.isValidJpeg(byteArrayOf(0x00, 0x01, 0x02)))
    }
}
