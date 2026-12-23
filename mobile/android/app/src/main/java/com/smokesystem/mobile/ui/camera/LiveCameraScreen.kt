package com.smokesystem.mobile.ui.camera

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.net.Uri
import android.provider.Settings
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.view.PreviewView
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Cameraswitch
import androidx.compose.material.icons.filled.FlashOff
import androidx.compose.material.icons.filled.FlashOn
import androidx.compose.material.icons.filled.PlayArrow
import androidx.compose.material.icons.filled.Stop
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.FilterChip
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import androidx.lifecycle.LifecycleOwner
import com.smokesystem.mobile.R
import com.smokesystem.mobile.camera.CameraManager
import com.smokesystem.mobile.model.CameraResolutionPreset
import com.smokesystem.mobile.model.ConnectionState
import com.smokesystem.mobile.repository.SmokeUiState
import com.smokesystem.mobile.ui.home.StatusPill
import com.smokesystem.mobile.ui.theme.StatusCoralRed
import com.smokesystem.mobile.ui.theme.StatusEmerald

@Composable
fun LiveCameraScreen(
    uiState: SmokeUiState,
    cameraManager: CameraManager,
    bindingLifecycleOwner: LifecycleOwner,
    onStartStreaming: (onBackendReady: () -> Unit) -> Unit,
    onStopStreaming: () -> Unit,
    onJpegCaptured: (ByteArray) -> Unit,
    onCaptureFpsUpdated: (Double) -> Unit,
    onUpdateSettingsOnly: (CameraResolutionPreset, Int) -> Unit,
    onCameraControlsChanged: (hasFlash: Boolean?, flashEnabled: Boolean?, isFront: Boolean?) -> Unit,
) {
    val context = LocalContext.current
    val scroll = rememberScrollState()

    var hasCameraPermission by remember {
        mutableStateOf(
            ContextCompat.checkSelfPermission(context, Manifest.permission.CAMERA) ==
                PackageManager.PERMISSION_GRANTED,
        )
    }
    var cameraError by remember { mutableStateOf<String?>(null) }

    val permissionLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.RequestPermission(),
    ) { granted ->
        hasCameraPermission = granted
    }

    val previewView = remember {
        PreviewView(context).apply {
            scaleType = PreviewView.ScaleType.FIT_CENTER
        }
    }
    val latestStreamingActive by rememberUpdatedState(uiState.telemetry.streamingActive)

    Column(
        modifier = Modifier
            .fillMaxSize()
            .verticalScroll(scroll)
            .padding(16.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        // Server disconnection banner
        if (uiState.connectionState != ConnectionState.CONNECTED && uiState.connectionState != ConnectionState.MODEL_NOT_READY) {
            Card(
                colors = CardDefaults.cardColors(containerColor = StatusCoralRed.copy(alpha = 0.14f)),
                modifier = Modifier.fillMaxWidth(),
            ) {
                Text(
                    text = "Laptop server is disconnected (${uiState.connectionState.displayLabel}). Connect in Home or Settings before streaming.",
                    modifier = Modifier.padding(12.dp),
                    color = StatusCoralRed,
                    style = MaterialTheme.typography.bodySmall,
                    fontWeight = FontWeight.Medium,
                )
            }
        }

        if (!hasCameraPermission) {
            Card(modifier = Modifier.fillMaxWidth()) {
                Column(modifier = Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
                    Text("Camera Permission Required", style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.Bold)
                    Text(stringResource(R.string.camera_permission_rationale), style = MaterialTheme.typography.bodySmall)
                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        Button(onClick = { permissionLauncher.launch(Manifest.permission.CAMERA) }) {
                            Text("Grant Camera Permission")
                        }
                        OutlinedButton(
                            onClick = {
                                val intent = Intent(Settings.ACTION_APPLICATION_DETAILS_SETTINGS).apply {
                                    data = Uri.fromParts("package", context.packageName, null)
                                }
                                context.startActivity(intent)
                            },
                        ) {
                            Text("Open App Settings")
                        }
                    }
                }
            }
            return
        }

        // Camera Preview + Top Status Overlays
        Box(
            modifier = Modifier
                .fillMaxWidth()
                .height(260.dp)
                .background(Color.Black),
        ) {
            DisposableEffect(bindingLifecycleOwner, uiState.settings.resolution, uiState.isFrontCamera) {
                cameraManager.bindCamera(
                    lifecycleOwner = bindingLifecycleOwner,
                    previewView = previewView,
                    resolution = uiState.settings.resolution,
                    onHasFlashChanged = { supported -> onCameraControlsChanged(supported, null, null) },
                    onCaptureFpsUpdated = onCaptureFpsUpdated,
                    onJpegFrameCaptured = onJpegCaptured,
                    onCameraError = { err -> cameraError = err },
                )
                onDispose {
                    if (latestStreamingActive) {
                        // Detach Preview surface while keeping ImageAnalysis streaming across tabs
                        cameraManager.bindCamera(
                            lifecycleOwner = bindingLifecycleOwner,
                            previewView = null,
                            resolution = uiState.settings.resolution,
                            onHasFlashChanged = { supported -> onCameraControlsChanged(supported, null, null) },
                            onCaptureFpsUpdated = onCaptureFpsUpdated,
                            onJpegFrameCaptured = onJpegCaptured,
                            onCameraError = { err -> cameraError = err },
                        )
                    } else {
                        cameraManager.unbind()
                    }
                }
            }

            AndroidView(
                factory = { previewView },
                modifier = Modifier.fillMaxSize(),
            )

            // Visible transmission indicator (Privacy requirement)
            Surface(
                modifier = Modifier
                    .align(Alignment.TopStart)
                    .padding(10.dp),
                color = Color.Black.copy(alpha = 0.65f),
                shape = MaterialTheme.shapes.small,
            ) {
                Row(
                    modifier = Modifier.padding(horizontal = 8.dp, vertical = 4.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(6.dp),
                ) {
                    StatusPill(
                        text = if (uiState.telemetry.streamingActive) "TRANSMITTING LIVE" else "PREVIEW ONLY",
                        color = if (uiState.telemetry.streamingActive) StatusCoralRed else StatusEmerald,
                    )
                }
            }

            // Lens switch & Flash controls
            Row(
                modifier = Modifier
                    .align(Alignment.TopEnd)
                    .padding(6.dp),
            ) {
                if (uiState.hasFlash && !uiState.isFrontCamera) {
                    IconButton(
                        onClick = {
                            val next = cameraManager.setFlashEnabled(!uiState.flashEnabled)
                            onCameraControlsChanged(null, next, null)
                        },
                    ) {
                        Icon(
                            imageVector = if (uiState.flashEnabled) Icons.Default.FlashOn else Icons.Default.FlashOff,
                            contentDescription = "Toggle Flash",
                            tint = Color.White,
                        )
                    }
                }
                IconButton(
                    onClick = {
                        val facing = cameraManager.toggleLensFacing()
                        val isFront = facing == androidx.camera.core.CameraSelector.LENS_FACING_FRONT
                        onCameraControlsChanged(null, false, isFront)
                    },
                ) {
                    Icon(
                        imageVector = Icons.Default.Cameraswitch,
                        contentDescription = "Switch Front/Rear Camera",
                        tint = Color.White,
                    )
                }
            }
        }

        cameraError?.let { err ->
            Text(err, color = StatusCoralRed, style = MaterialTheme.typography.bodySmall)
        }

        // Start / Stop Streaming Controls
        Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(10.dp)) {
            Button(
                onClick = {
                    onStartStreaming {
                        cameraManager.startFrameCapture(
                            targetFps = uiState.settings.uploadFps,
                            quality = uiState.settings.jpegQuality,
                        )
                    }
                },
                enabled = !uiState.telemetry.streamingActive,
                modifier = Modifier.weight(1f),
            ) {
                Icon(Icons.Default.PlayArrow, contentDescription = null)
                Spacer(Modifier.padding(3.dp))
                Text("Start Streaming")
            }

            Button(
                onClick = {
                    cameraManager.stopFrameCapture()
                    onStopStreaming()
                },
                enabled = uiState.telemetry.streamingActive,
                colors = ButtonDefaults.buttonColors(containerColor = StatusCoralRed),
                modifier = Modifier.weight(1f),
            ) {
                Icon(Icons.Default.Stop, contentDescription = null)
                Spacer(Modifier.padding(3.dp))
                Text("Stop Streaming")
            }
        }

        // Resolution & FPS selectors
        Text("Resolution", style = MaterialTheme.typography.labelLarge)
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            CameraResolutionPreset.entries.forEach { preset ->
                FilterChip(
                    selected = uiState.settings.resolution == preset,
                    onClick = {
                        onUpdateSettingsOnly(preset, uiState.settings.uploadFps)
                    },
                    label = { Text(preset.label.substringBefore(" (")) },
                )
            }
        }

        Text("Upload FPS Cap (Conservative LAN target: 10 FPS)", style = MaterialTheme.typography.labelLarge)
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            listOf(5, 8, 10, 12).forEach { fps ->
                FilterChip(
                    selected = uiState.settings.uploadFps == fps,
                    onClick = {
                        cameraManager.updateStreamTuning(fps, uiState.settings.jpegQuality)
                        onUpdateSettingsOnly(uiState.settings.resolution, fps)
                    },
                    label = { Text("$fps FPS") },
                )
            }
        }

        // Real-time Capture & Upload Telemetry Card
        Card(
            modifier = Modifier.fillMaxWidth(),
            colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surfaceVariant),
        ) {
            Column(modifier = Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                Text("Live Upload Telemetry", style = MaterialTheme.typography.titleSmall, fontWeight = FontWeight.Bold)
                Text(
                    "Upload FPS: ${"%.1f".format(uiState.telemetry.uploadFps)} | Capture FPS: ${"%.1f".format(uiState.telemetry.captureFps)}",
                    style = MaterialTheme.typography.bodySmall,
                )
                Text(
                    "Avg Upload Latency: ${"%.1f".format(uiState.telemetry.avgUploadLatencyMs)} ms",
                    style = MaterialTheme.typography.bodySmall,
                )
                Text(
                    "Frames Sent: ${uiState.telemetry.framesSent} | Failed: ${uiState.telemetry.framesFailed} | Dropped (Phone/Laptop): ${uiState.telemetry.framesDroppedLocal}/${uiState.telemetry.framesDroppedBackend}",
                    style = MaterialTheme.typography.bodySmall,
                )
                uiState.telemetry.lastError?.let {
                    Text("Last Error: $it", color = StatusCoralRed, style = MaterialTheme.typography.bodySmall)
                }
            }
        }
    }
}
