package com.smokesystem.mobile.network

import com.smokesystem.mobile.utils.NetworkValidator
import okhttp3.OkHttpClient
import java.util.concurrent.TimeUnit

object ApiClient {
    fun createRestClient(timeoutSeconds: Int = 5): OkHttpClient {
        val clamped = NetworkValidator.clampTimeoutSeconds(timeoutSeconds).toLong()
        return OkHttpClient.Builder()
            .connectTimeout(clamped, TimeUnit.SECONDS)
            .readTimeout(clamped, TimeUnit.SECONDS)
            .writeTimeout(clamped, TimeUnit.SECONDS)
            .callTimeout(clamped + 2L, TimeUnit.SECONDS)
            .retryOnConnectionFailure(false)
            .build()
    }

    fun createStreamClient(connectTimeoutSeconds: Int = 5): OkHttpClient {
        val clamped = NetworkValidator.clampTimeoutSeconds(connectTimeoutSeconds).toLong()
        return OkHttpClient.Builder()
            .connectTimeout(clamped, TimeUnit.SECONDS)
            .readTimeout(15, TimeUnit.SECONDS)
            .callTimeout(0, TimeUnit.SECONDS) // Long-lived MJPEG stream; terminated cleanly on session stop
            .retryOnConnectionFailure(false)
            .build()
    }
}
