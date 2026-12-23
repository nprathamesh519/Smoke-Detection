package com.smokesystem.mobile

import com.smokesystem.mobile.utils.NetworkValidator
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class NetworkValidatorTest {
    @Test
    fun acceptsValidPrivateLanAddressesAndLocalhost() {
        assertEquals("http://192.168.1.42:8000", NetworkValidator.buildBaseUrl("192.168.1.42", 8000).getOrThrow())
        assertEquals("http://10.0.0.15:8080", NetworkValidator.buildBaseUrl("10.0.0.15", 8080).getOrThrow())
        assertEquals("http://172.16.4.10:8000", NetworkValidator.buildBaseUrl("172.16.4.10", 8000).getOrThrow())
        assertEquals("http://127.0.0.1:8000", NetworkValidator.buildBaseUrl("127.0.0.1", 8000).getOrThrow())
        assertEquals("http://laptop.local:8000", NetworkValidator.buildBaseUrl("laptop.local", 8000).getOrThrow())
    }

    @Test
    fun rejectsEmptyPublicOrMalformedAddressesAndInvalidPorts() {
        assertTrue(NetworkValidator.buildBaseUrl("", 8000).isFailure)
        assertTrue(NetworkValidator.buildBaseUrl("not_an_ip", 8000).isFailure)
        assertTrue(NetworkValidator.buildBaseUrl("8.8.8.8", 8000).isFailure)
        assertTrue(NetworkValidator.buildBaseUrl("192.168.1.42", 0).isFailure)
        assertTrue(NetworkValidator.buildBaseUrl("192.168.1.42", 70000).isFailure)
        assertFalse(NetworkValidator.isPrivateLocalIpv4("1.1.1.1"))
    }

    @Test
    fun clampsFpsQualityAndTimeoutsSafely() {
        assertEquals(10, NetworkValidator.clampUploadFps(10))
        assertEquals(15, NetworkValidator.clampUploadFps(60))
        assertEquals(1, NetworkValidator.clampUploadFps(-5))
        assertEquals(80, NetworkValidator.clampJpegQuality(80))
        assertEquals(95, NetworkValidator.clampJpegQuality(100))
        assertEquals(5, NetworkValidator.clampTimeoutSeconds(5))
    }
}
