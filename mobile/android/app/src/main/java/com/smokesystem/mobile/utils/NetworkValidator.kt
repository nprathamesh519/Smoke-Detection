package com.smokesystem.mobile.utils

object NetworkValidator {
    private val IPV4_REGEX = Regex("^((25[0-5]|2[0-4]\\d|1\\d\\d|[1-9]?\\d)\\.){3}(25[0-5]|2[0-4]\\d|1\\d\\d|[1-9]?\\d)$")
    private val MDNS_LOCAL_REGEX = Regex("^[a-zA-Z0-9][a-zA-Z0-9-]{0,62}\\.local$")

    fun validateHost(rawHost: String): Result<String> {
        val trimmed = rawHost.trim()
            .removePrefix("http://")
            .removePrefix("https://")
            .substringBefore("/")
            .substringBefore(":")
            .trim()
        if (trimmed.isEmpty()) {
            return Result.failure(IllegalArgumentException("Enter the laptop's local Wi-Fi IPv4 address (e.g. 192.168.1.25)."))
        }
        if (trimmed.equals("localhost", ignoreCase = true) || trimmed == "127.0.0.1" || trimmed == "10.0.2.2") {
            return Result.success(trimmed)
        }
        if (MDNS_LOCAL_REGEX.matches(trimmed)) {
            return Result.success(trimmed)
        }
        if (!IPV4_REGEX.matches(trimmed)) {
            return Result.failure(
                IllegalArgumentException("Invalid IPv4 address '$trimmed'. Enter a valid local IP such as 192.168.1.25."),
            )
        }
        if (!isPrivateLocalIpv4(trimmed)) {
            return Result.failure(
                IllegalArgumentException(
                    "Only private local Wi-Fi IPv4 addresses (192.168.x.x, 10.x.x.x, 172.16-31.x.x) are permitted.",
                ),
            )
        }
        return Result.success(trimmed)
    }

    fun isPrivateLocalIpv4(ip: String): Boolean {
        if (!IPV4_REGEX.matches(ip)) return false
        val octets = ip.split(".").map { it.toInt() }
        return when {
            octets[0] == 10 -> true
            octets[0] == 192 && octets[1] == 168 -> true
            octets[0] == 172 && octets[1] in 16..31 -> true
            octets[0] == 127 -> true
            else -> false
        }
    }

    fun validatePort(port: Int): Result<Int> {
        return if (port in 1..65535) {
            Result.success(port)
        } else {
            Result.failure(IllegalArgumentException("Port must be between 1 and 65535."))
        }
    }

    fun buildBaseUrl(rawHost: String, port: Int): Result<String> {
        val host = validateHost(rawHost).getOrElse { return Result.failure(it) }
        val validPort = validatePort(port).getOrElse { return Result.failure(it) }
        return Result.success("http://$host:$validPort")
    }

    fun clampUploadFps(fps: Int): Int = fps.coerceIn(1, 15)

    fun clampJpegQuality(quality: Int): Int = quality.coerceIn(30, 95)

    fun clampTimeoutSeconds(seconds: Int): Int = seconds.coerceIn(2, 30)
}
