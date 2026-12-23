package com.smokesystem.mobile.utils

import android.util.Log

/**
 * Token-safe logger that redacts credentials and never prints camera frame bytes.
 */
object SafeLogger {
    private const val TAG = "SmokeVisionAI"
    private val TOKEN_REGEX = Regex("(Bearer\\s+|X-API-Token\\s*[=:]\\s*|token\\s*[=:]\\s*)([^\\s,;'\"]+)", RegexOption.IGNORE_CASE)

    fun redact(message: String, knownSecret: String = ""): String {
        var out = message
        val secret = knownSecret.trim()
        if (secret.length >= 4) {
            out = out.replace(secret, "[REDACTED]")
        }
        return TOKEN_REGEX.replace(out) { m -> "${m.groupValues[1]}[REDACTED]" }
    }

    fun i(message: String, knownSecret: String = "") {
        runCatching { Log.i(TAG, redact(message, knownSecret)) }
    }

    fun w(message: String, knownSecret: String = "") {
        runCatching { Log.w(TAG, redact(message, knownSecret)) }
    }

    fun e(message: String, throwable: Throwable? = null, knownSecret: String = "") {
        runCatching {
            val safe = redact(message, knownSecret)
            if (throwable != null) {
                Log.e(TAG, "$safe (${redact(throwable.message.orEmpty(), knownSecret)})")
            } else {
                Log.e(TAG, safe)
            }
        }
    }
}
