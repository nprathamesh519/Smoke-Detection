package com.smokesystem.mobile.viewmodel

import android.graphics.Bitmap
import androidx.lifecycle.ViewModel
import androidx.lifecycle.ViewModelProvider
import androidx.lifecycle.viewModelScope
import com.smokesystem.mobile.model.ServerSettings
import com.smokesystem.mobile.model.StreamDisplayMode
import com.smokesystem.mobile.repository.SmokeRepository
import com.smokesystem.mobile.repository.SmokeUiState
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.launch

class SmokeViewModel(
    private val repository: SmokeRepository,
) : ViewModel() {

    val uiState: StateFlow<SmokeUiState> = repository.uiState
    val latestBitmap: StateFlow<Bitmap?> = repository.latestMjpegBitmap

    fun connectToLaptop() {
        viewModelScope.launch {
            repository.connectToLaptop()
        }
    }

    fun startStreamingSession(onReadyForCameraCapture: () -> Unit = {}) {
        viewModelScope.launch {
            val res = repository.startPushStreamingSession()
            if (res.isSuccess) {
                onReadyForCameraCapture()
            }
        }
    }

    fun stopStreamingSession() {
        viewModelScope.launch {
            repository.stopStreamingSession()
        }
    }

    fun onJpegFrameCaptured(jpegBytes: ByteArray) {
        repository.enqueueCapturedJpeg(jpegBytes)
    }

    fun onCaptureFpsUpdated(fps: Double) {
        repository.updateCaptureFps(fps)
    }

    fun toggleBackendEnhancement(enabled: Boolean) {
        viewModelScope.launch {
            repository.toggleBackendEnhancement(enabled)
        }
    }

    fun startResultStream(mode: StreamDisplayMode) {
        repository.startResultStream(mode)
    }

    fun stopResultStream() {
        repository.stopResultStream()
    }

    fun saveSettingsAndReconnect(settings: ServerSettings, newToken: String?) {
        repository.saveSettings(settings, newToken)
        connectToLaptop()
    }

    fun saveSettingsOnly(settings: ServerSettings, newToken: String?) {
        repository.saveSettings(settings, newToken)
    }

    fun clearToken() {
        repository.clearSavedToken()
    }

    fun updateCameraControlsState(hasFlash: Boolean? = null, flashEnabled: Boolean? = null, isFront: Boolean? = null) {
        repository.updateCameraControlsState(hasFlash = hasFlash, flashEnabled = flashEnabled, isFront = isFront)
    }

    override fun onCleared() {
        super.onCleared()
        repository.shutdown()
    }
}

class SmokeViewModelFactory(
    private val repository: SmokeRepository,
) : ViewModelProvider.Factory {
    @Suppress("UNCHECKED_CAST")
    override fun <T : ViewModel> create(modelClass: Class<T>): T {
        if (modelClass.isAssignableFrom(SmokeViewModel::class.java)) {
            return SmokeViewModel(repository) as T
        }
        throw IllegalArgumentException("Unknown ViewModel class: ${modelClass.name}")
    }
}
