package com.smokesystem.mobile.utils

import android.content.Context
import android.content.SharedPreferences
import androidx.security.crypto.EncryptedSharedPreferences
import androidx.security.crypto.MasterKey
import com.smokesystem.mobile.model.CameraResolutionPreset
import com.smokesystem.mobile.model.ServerSettings
import com.smokesystem.mobile.model.StreamDisplayMode

/**
 * Abstraction over Keystore-backed encrypted credential storage so JVM unit tests can run deterministically.
 */
interface CredentialAndSettingsStore {
    fun saveApiToken(token: String)
    fun readApiToken(): String
    fun clearApiToken()
    fun hasApiToken(): Boolean
    fun maskedTokenStatus(): String = if (hasApiToken()) "Configured (••••••••)" else "Not set"
    fun saveSettings(settings: ServerSettings)
    fun loadSettings(): ServerSettings
}

class EncryptedCredentialStore(context: Context) : CredentialAndSettingsStore {
    private val appContext = context.applicationContext

    private val encryptedPrefs: SharedPreferences by lazy {
        val masterKey = MasterKey.Builder(appContext)
            .setKeyScheme(MasterKey.KeyScheme.AES256_GCM)
            .build()
        EncryptedSharedPreferences.create(
            appContext,
            ENCRYPTED_PREFS_NAME,
            masterKey,
            EncryptedSharedPreferences.PrefKeyEncryptionScheme.AES256_SIV,
            EncryptedSharedPreferences.PrefValueEncryptionScheme.AES256_GCM,
        )
    }

    private val plainSettingsPrefs: SharedPreferences by lazy {
        appContext.getSharedPreferences(SETTINGS_PREFS_NAME, Context.MODE_PRIVATE)
    }

    override fun saveApiToken(token: String) {
        val trimmed = token.trim()
        if (trimmed.isEmpty()) return
        encryptedPrefs.edit().putString(KEY_API_TOKEN, trimmed).apply()
    }

    override fun readApiToken(): String {
        return encryptedPrefs.getString(KEY_API_TOKEN, "")?.trim().orEmpty()
    }

    override fun clearApiToken() {
        encryptedPrefs.edit().remove(KEY_API_TOKEN).apply()
    }

    override fun hasApiToken(): Boolean = readApiToken().isNotEmpty()

    override fun saveSettings(settings: ServerSettings) {
        plainSettingsPrefs.edit()
            .putString(KEY_HOST_IP, settings.serverIp.trim())
            .putInt(KEY_PORT, NetworkValidator.validatePort(settings.port).getOrDefault(8000))
            .putString(KEY_RESOLUTION, settings.resolution.name)
            .putInt(KEY_JPEG_QUALITY, NetworkValidator.clampJpegQuality(settings.jpegQuality))
            .putInt(KEY_UPLOAD_FPS, NetworkValidator.clampUploadFps(settings.uploadFps))
            .putInt(KEY_TIMEOUT_SEC, NetworkValidator.clampTimeoutSeconds(settings.timeoutSeconds))
            .putString(KEY_DISPLAY_MODE, settings.preferredDisplayMode.name)
            .putBoolean(KEY_ENHANCEMENT_ENABLED, settings.enhancementEnabled)
            .apply()
    }

    override fun loadSettings(): ServerSettings {
        val resName = plainSettingsPrefs.getString(KEY_RESOLUTION, CameraResolutionPreset.HD_720P.name)
        val modeName = plainSettingsPrefs.getString(KEY_DISPLAY_MODE, StreamDisplayMode.COMPARE.name)
        return ServerSettings(
            serverIp = plainSettingsPrefs.getString(KEY_HOST_IP, "") ?: "",
            port = plainSettingsPrefs.getInt(KEY_PORT, 8000),
            resolution = CameraResolutionPreset.entries.firstOrNull { it.name == resName }
                ?: CameraResolutionPreset.HD_720P,
            jpegQuality = plainSettingsPrefs.getInt(KEY_JPEG_QUALITY, 80),
            uploadFps = plainSettingsPrefs.getInt(KEY_UPLOAD_FPS, 10),
            timeoutSeconds = plainSettingsPrefs.getInt(KEY_TIMEOUT_SEC, 5),
            preferredDisplayMode = StreamDisplayMode.entries.firstOrNull { it.name == modeName }
                ?: StreamDisplayMode.COMPARE,
            enhancementEnabled = plainSettingsPrefs.getBoolean(KEY_ENHANCEMENT_ENABLED, true),
        )
    }

    private companion object {
        const val ENCRYPTED_PREFS_NAME = "smoke_vision_secure_creds"
        const val SETTINGS_PREFS_NAME = "smoke_vision_settings"
        const val KEY_API_TOKEN = "lan_api_token"
        const val KEY_HOST_IP = "server_ip"
        const val KEY_PORT = "server_port"
        const val KEY_RESOLUTION = "camera_resolution"
        const val KEY_JPEG_QUALITY = "jpeg_quality"
        const val KEY_UPLOAD_FPS = "upload_fps"
        const val KEY_TIMEOUT_SEC = "timeout_seconds"
        const val KEY_DISPLAY_MODE = "display_mode"
        const val KEY_ENHANCEMENT_ENABLED = "enhancement_enabled"
    }
}

class InMemoryCredentialStore(
    initialToken: String = "",
    initialSettings: ServerSettings = ServerSettings(),
) : CredentialAndSettingsStore {
    private var token: String = initialToken.trim()
    private var settings: ServerSettings = initialSettings

    override fun saveApiToken(token: String) {
        val clean = token.trim()
        if (clean.isNotEmpty()) this.token = clean
    }

    override fun readApiToken(): String = token

    override fun clearApiToken() {
        token = ""
    }

    override fun hasApiToken(): Boolean = token.isNotEmpty()

    override fun saveSettings(settings: ServerSettings) {
        this.settings = settings
    }

    override fun loadSettings(): ServerSettings = settings
}
