package com.smokesystem.mobile.ui.home

import androidx.compose.foundation.layout.Arrangement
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
import androidx.compose.material.icons.filled.CameraAlt
import androidx.compose.material.icons.filled.Link
import androidx.compose.material.icons.filled.Settings
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import com.smokesystem.mobile.model.ConnectionState
import com.smokesystem.mobile.repository.SmokeUiState
import com.smokesystem.mobile.ui.theme.StatusAmber
import com.smokesystem.mobile.ui.theme.StatusCoralRed
import com.smokesystem.mobile.ui.theme.StatusEmerald

@Composable
fun HomeScreen(
    uiState: SmokeUiState,
    onConnectClick: () -> Unit,
    onOpenCameraClick: () -> Unit,
    onOpenSettingsClick: () -> Unit,
) {
    val scroll = rememberScrollState()
    val statusColor = when (uiState.connectionState) {
        ConnectionState.CONNECTED -> StatusEmerald
        ConnectionState.MODEL_NOT_READY, ConnectionState.CONNECTING -> StatusAmber
        ConnectionState.DISCONNECTED, ConnectionState.AUTH_ERROR, ConnectionState.ERROR -> StatusCoralRed
    }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .verticalScroll(scroll)
            .padding(16.dp),
        verticalArrangement = Arrangement.spacedBy(14.dp),
    ) {
        Text(
            text = "SmokeVision AI",
            style = MaterialTheme.typography.headlineMedium,
            fontWeight = FontWeight.Bold,
        )
        Text(
            text = "Mobile camera bridge to Laptop NVIDIA GPU (SmokeNet-Lite)",
            style = MaterialTheme.typography.bodyMedium,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
        )

        // Status Overview Card
        Card(
            modifier = Modifier.fillMaxWidth(),
            colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surfaceVariant),
        ) {
            Column(modifier = Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Text("Connection Status", style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.SemiBold)
                    StatusPill(text = uiState.connectionState.displayLabel, color = statusColor)
                }

                StatusRow("Laptop Server", uiState.settings.baseUrlOrNull() ?: "Not configured (open Settings)")
                StatusRow(
                    "Model Status",
                    uiState.modelStatus?.let {
                        "${it.statusIndicator} (${it.modelName}, ${it.device.uppercase()} ${it.precision.uppercase()})"
                    } ?: "Unknown (connect to check)",
                )
                StatusRow(
                    "Camera Session",
                    when {
                        uiState.telemetry.streamingActive -> "STREAMING LIVE (${uiState.telemetry.framesSent} sent)"
                        uiState.cameraStatus?.connected == true -> uiState.cameraStatus.statusIndicator
                        else -> "CAMERA DISCONNECTED"
                    },
                )

                Text(
                    text = uiState.connectionMessage,
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }
        }

        // Primary Actions
        Button(
            onClick = onConnectClick,
            modifier = Modifier.fillMaxWidth(),
        ) {
            Icon(Icons.Default.Link, contentDescription = null)
            Spacer(Modifier.padding(4.dp))
            Text("Connect to Laptop")
        }

        Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(10.dp)) {
            FilledTonalButton(
                onClick = onOpenCameraClick,
                modifier = Modifier.weight(1f),
            ) {
                Icon(Icons.Default.CameraAlt, contentDescription = null)
                Spacer(Modifier.padding(4.dp))
                Text("Start Camera")
            }
            OutlinedButton(
                onClick = onOpenSettingsClick,
                modifier = Modifier.weight(1f),
            ) {
                Icon(Icons.Default.Settings, contentDescription = null)
                Spacer(Modifier.padding(4.dp))
                Text("Settings")
            }
        }

        // How the system works
        Card(modifier = Modifier.fillMaxWidth()) {
            Column(modifier = Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Text("How SmokeVision AI Works", style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.SemiBold)
                Text(
                    "1. Connect this phone and your Windows laptop to the same private Wi-Fi network.\n" +
                        "2. Start the laptop FastAPI server in LAN mode and enter its IPv4 address + API token in Settings.\n" +
                        "3. CameraX captures controlled 720p JPEG frames (10 FPS default) with bounded queue size 2.\n" +
                        "4. Your laptop's GTX 1650 GPU runs SmokeNet-Lite (FP32) and streams Original, Enhanced, and Compare MJPEG feeds back to your phone and Streamlit dashboard.",
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }
        }
        Spacer(Modifier.height(8.dp))
    }
}

@Composable
fun StatusPill(text: String, color: Color) {
    Surface(
        color = color.copy(alpha = 0.16f),
        shape = MaterialTheme.shapes.small,
    ) {
        Text(
            text = text,
            modifier = Modifier.padding(horizontal = 10.dp, vertical = 4.dp),
            color = color,
            style = MaterialTheme.typography.labelMedium,
            fontWeight = FontWeight.Bold,
        )
    }
}

@Composable
private fun StatusRow(label: String, value: String) {
    Row(
        modifier = Modifier.fillMaxWidth(),
        horizontalArrangement = Arrangement.SpaceBetween,
    ) {
        Text(label, style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
        Text(value, style = MaterialTheme.typography.bodyMedium, fontWeight = FontWeight.Medium)
    }
}
