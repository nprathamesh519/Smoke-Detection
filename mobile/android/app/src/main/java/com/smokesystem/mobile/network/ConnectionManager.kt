package com.smokesystem.mobile.network

import android.content.Context
import android.net.ConnectivityManager
import android.net.NetworkCapabilities
import com.smokesystem.mobile.model.ConnectionState
import com.smokesystem.mobile.model.HealthStatus
import com.smokesystem.mobile.model.ModelStatusInfo
import com.smokesystem.mobile.model.ServerSettings
import com.smokesystem.mobile.model.SystemStatusResponse
import com.smokesystem.mobile.utils.NetworkValidator

interface NetworkAvailabilityChecker {
    fun isNetworkConnected(): Boolean
}

class AndroidNetworkChecker(context: Context) : NetworkAvailabilityChecker {
    private val cm = context.applicationContext.getSystemService(Context.CONNECTIVITY_SERVICE) as ConnectivityManager

    override fun isNetworkConnected(): Boolean {
        val network = cm.activeNetwork ?: return false
        val caps = cm.getNetworkCapabilities(network) ?: return false
        return caps.hasCapability(NetworkCapabilities.NET_CAPABILITY_INTERNET) ||
            caps.hasTransport(NetworkCapabilities.TRANSPORT_WIFI)
    }
}

data class ConnectionCheckResult(
    val connectionState: ConnectionState,
    val baseUrl: String?,
    val health: HealthStatus? = null,
    val systemStatus: SystemStatusResponse? = null,
    val modelStatus: ModelStatusInfo? = null,
    val message: String,
)

/**
 * Coordinates the Phase 7 connection workflow:
 * validate URL -> check connectivity -> GET /health -> GET /api/system/status -> GET /api/model/status.
 */
class ConnectionManager(
    private val apiService: ApiService,
    private val networkChecker: NetworkAvailabilityChecker,
) {
    suspend fun connectAndVerify(
        settings: ServerSettings,
        apiToken: String,
    ): ConnectionCheckResult {
        if (!networkChecker.isNetworkConnected()) {
            return ConnectionCheckResult(
                connectionState = ConnectionState.DISCONNECTED,
                baseUrl = null,
                message = "No active Wi-Fi or local network connection detected.",
            )
        }

        val baseUrl = NetworkValidator.buildBaseUrl(settings.serverIp, settings.port).getOrElse { err ->
            return ConnectionCheckResult(
                connectionState = ConnectionState.ERROR,
                baseUrl = null,
                message = err.message ?: "Invalid server IP or port.",
            )
        }

        val health = apiService.fetchHealth(baseUrl).getOrElse { err ->
            return ConnectionCheckResult(
                connectionState = ConnectionState.ERROR,
                baseUrl = baseUrl,
                message = err.message ?: "Unable to reach laptop /health endpoint.",
            )
        }

        val sys = apiService.fetchSystemStatus(baseUrl).getOrElse { err ->
            return ConnectionCheckResult(
                connectionState = ConnectionState.ERROR,
                baseUrl = baseUrl,
                health = health,
                message = err.message ?: "Failed querying /api/system/status.",
            )
        }

        val model = apiService.fetchModelStatus(baseUrl).getOrElse { err ->
            return ConnectionCheckResult(
                connectionState = ConnectionState.ERROR,
                baseUrl = baseUrl,
                health = health,
                systemStatus = sys,
                message = err.message ?: "Failed querying /api/model/status.",
            )
        }

        if (sys.lanMode && !sys.tokenConfigured) {
            return ConnectionCheckResult(
                connectionState = ConnectionState.AUTH_ERROR,
                baseUrl = baseUrl,
                health = health,
                systemStatus = sys,
                modelStatus = model,
                message = "Laptop is in LAN mode without SMOKE_API_TOKEN configured in .env.",
            )
        }

        if (sys.tokenRequired && apiToken.isBlank()) {
            return ConnectionCheckResult(
                connectionState = ConnectionState.AUTH_ERROR,
                baseUrl = baseUrl,
                health = health,
                systemStatus = sys,
                modelStatus = model,
                message = "Laptop LAN mode requires an API token. Enter the token in Settings.",
            )
        }

        if (!model.loaded) {
            return ConnectionCheckResult(
                connectionState = ConnectionState.MODEL_NOT_READY,
                baseUrl = baseUrl,
                health = health,
                systemStatus = sys,
                modelStatus = model,
                message = "Connected to laptop, but SmokeNet-Lite is NOT READY (${model.modelStatus}).",
            )
        }

        return ConnectionCheckResult(
            connectionState = ConnectionState.CONNECTED,
            baseUrl = baseUrl,
            health = health,
            systemStatus = sys,
            modelStatus = model,
            message = "Connected to laptop (${model.modelName}, ${model.device.uppercase()} ${model.precision.uppercase()}).",
        )
    }
}
