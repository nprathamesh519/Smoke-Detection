package com.smokesystem.mobile.ui.results

import android.graphics.Bitmap
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.FilterChip
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import com.smokesystem.mobile.model.ConnectionState
import com.smokesystem.mobile.model.StreamDisplayMode
import com.smokesystem.mobile.repository.SmokeUiState
import com.smokesystem.mobile.ui.home.StatusPill
import com.smokesystem.mobile.ui.theme.StatusAmber
import com.smokesystem.mobile.ui.theme.StatusCoralRed
import com.smokesystem.mobile.ui.theme.StatusEmerald

@Composable
fun AiResultsScreen(
    uiState: SmokeUiState,
    latestBitmap: Bitmap?,
    onStartResultStream: (StreamDisplayMode) -> Unit,
    onStopResultStream: () -> Unit,
    onToggleEnhancement: (Boolean) -> Unit,
) {
    val scroll = rememberScrollState()
    val modelIndicator = uiState.modelStatus?.statusIndicator ?: "MODEL NOT READY"
    val enhancementUnavailable =
        !uiState.settings.enhancementEnabled ||
            uiState.modelStatus?.loaded != true ||
            uiState.modelStatus.lastGpuError != null

    // Automatically subscribe/restart when connected or mode changes, and stop on leaving screen
    LaunchedEffect(uiState.connectionState, uiState.activeStreamMode) {
        if (uiState.connectionState == ConnectionState.CONNECTED ||
            uiState.connectionState == ConnectionState.MODEL_NOT_READY
        ) {
            val effectiveMode = if (uiState.activeStreamMode == StreamDisplayMode.ENHANCED && enhancementUnavailable) {
                StreamDisplayMode.ORIGINAL
            } else {
                uiState.activeStreamMode
            }
            onStartResultStream(effectiveMode)
        }
    }

    DisposableEffect(Unit) {
        onDispose {
            onStopResultStream()
        }
    }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .verticalScroll(scroll)
            .padding(16.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Text("Live AI Results", style = MaterialTheme.typography.headlineSmall, fontWeight = FontWeight.Bold)
            StatusPill(
                text = uiState.telemetry.mjpegStatus,
                color = if (uiState.telemetry.mjpegStatus == "STREAMING") StatusEmerald else StatusAmber,
            )
        }

        Text(
            text = "All SmokeNet-Lite CNN processing executes on your Windows Laptop GPU (${uiState.modelStatus?.device?.uppercase() ?: "GTX 1650"}).",
            style = MaterialTheme.typography.bodySmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
        )

        // Mode switcher (Original | Enhanced | Compare)
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            StreamDisplayMode.entries.forEach { mode ->
                FilterChip(
                    selected = uiState.activeStreamMode == mode,
                    onClick = { onStartResultStream(mode) },
                    label = { Text(mode.label) },
                )
            }
        }

        if (enhancementUnavailable && uiState.activeStreamMode != StreamDisplayMode.ORIGINAL) {
            Card(
                colors = CardDefaults.cardColors(containerColor = StatusAmber.copy(alpha = 0.16f)),
                modifier = Modifier.fillMaxWidth(),
            ) {
                Text(
                    text = "AI enhancement is currently unavailable ($modelIndicator). Showing original / fallback status without fake enhancement.",
                    modifier = Modifier.padding(10.dp),
                    style = MaterialTheme.typography.bodySmall,
                )
            }
        }

        // MJPEG Frame Viewport (only renders real decoded frames; no synthetic fake images)
        Box(
            modifier = Modifier
                .fillMaxWidth()
                .height(300.dp)
                .background(Color(0xFF0F172A)),
            contentAlignment = Alignment.Center,
        ) {
            val bmp = latestBitmap
            if (bmp != null && !bmp.isRecycled) {
                Image(
                    bitmap = bmp.asImageBitmap(),
                    contentDescription = "Live MJPEG Result Frame",
                    contentScale = ContentScale.Fit,
                    modifier = Modifier.fillMaxSize(),
                )
            } else {
                Text(
                    text = if (uiState.connectionState == ConnectionState.CONNECTED || uiState.connectionState == ConnectionState.MODEL_NOT_READY) {
                        "Waiting for live MJPEG frames from laptop (${uiState.activeStreamMode.path})..."
                    } else {
                        "Laptop disconnected. Connect and start streaming to view live feeds."
                    },
                    color = Color(0xFFCBD5E1),
                    style = MaterialTheme.typography.bodyMedium,
                    modifier = Modifier.padding(16.dp),
                )
            }
        }

        // Laptop Enhancement Toggle
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Column(modifier = Modifier.weight(1f)) {
                Text("Enable SmokeNet-Lite Enhancement", style = MaterialTheme.typography.bodyLarge, fontWeight = FontWeight.Medium)
                Text(
                    "Turn off anytime to compare against original video without GPU postprocessing.",
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }
            Switch(
                checked = uiState.settings.enhancementEnabled,
                onCheckedChange = onToggleEnhancement,
            )
        }

        // Genuine Stream Telemetry
        Card(
            modifier = Modifier.fillMaxWidth(),
            colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surfaceVariant),
        ) {
            Column(modifier = Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                Text("Stream & Laptop Performance", style = MaterialTheme.typography.titleSmall, fontWeight = FontWeight.Bold)
                Text(
                    "MJPEG Display FPS: ${"%.1f".format(uiState.telemetry.mjpegDisplayFps)} | Reconnects: ${uiState.telemetry.reconnectCount}",
                    style = MaterialTheme.typography.bodySmall,
                )
                val laptopPerf = uiState.systemStatus?.performance
                Text(
                    "Laptop CNN Infer: ${laptopPerf?.inferenceMs?.let { "%.1f ms".format(it) } ?: "N/A"} | Total Latency: ${laptopPerf?.totalLatencyMs?.let { "%.1f ms".format(it) } ?: "N/A"}",
                    style = MaterialTheme.typography.bodySmall,
                )
                Text(
                    "Laptop Infer FPS: ${laptopPerf?.inferenceFps?.let { "%.1f".format(it) } ?: "N/A"} | VRAM Alloc: ${laptopPerf?.gpuAllocatedMb?.let { "%.1f MB".format(it) } ?: "N/A"}",
                    style = MaterialTheme.typography.bodySmall,
                )
                uiState.telemetry.lastError?.let { err ->
                    Text("Stream Warning: $err", color = StatusCoralRed, style = MaterialTheme.typography.bodySmall)
                }
            }
        }
    }
}
