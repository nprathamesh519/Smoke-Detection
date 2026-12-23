package com.smokesystem.mobile.ui.settings

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.FilterChip
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Slider
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.text.input.PasswordVisualTransformation
import androidx.compose.ui.unit.dp
import com.smokesystem.mobile.model.CameraResolutionPreset
import com.smokesystem.mobile.model.ServerSettings
import com.smokesystem.mobile.model.StreamDisplayMode
import com.smokesystem.mobile.repository.SmokeUiState
import com.smokesystem.mobile.ui.theme.StatusCoralRed
import com.smokesystem.mobile.utils.NetworkValidator
import kotlin.math.roundToInt

@Composable
fun SettingsScreen(
    uiState: SmokeUiState,
    onSaveAndReconnect: (ServerSettings, String?) -> Unit,
    onClearToken: () -> Unit,
) {
    val scroll = rememberScrollState()
    val s = uiState.settings

    var ipText by remember(s.serverIp) { mutableStateOf(s.serverIp) }
    var portText by remember(s.port) { mutableStateOf(s.port.toString()) }
    // Never pre-populate plaintext API token after it has been saved
    var tokenInput by remember { mutableStateOf("") }
    var selectedResolution by remember(s.resolution) { mutableStateOf(s.resolution) }
    var jpegQuality by remember(s.jpegQuality) { mutableIntStateOf(s.jpegQuality) }
    var uploadFps by remember(s.uploadFps) { mutableIntStateOf(s.uploadFps) }
    var timeoutSeconds by remember(s.timeoutSeconds) { mutableIntStateOf(s.timeoutSeconds) }
    var preferredMode by remember(s.preferredDisplayMode) { mutableStateOf(s.preferredDisplayMode) }
    var validationError by remember { mutableStateOf<String?>(null) }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .verticalScroll(scroll)
            .padding(16.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        Text("Laptop & Stream Settings", style = MaterialTheme.typography.headlineSmall, fontWeight = FontWeight.Bold)

        OutlinedTextField(
            value = ipText,
            onValueChange = {
                ipText = it
                validationError = null
            },
            label = { Text("Laptop LAN IPv4 Address") },
            placeholder = { Text("e.g. 192.168.1.25") },
            singleLine = true,
            modifier = Modifier.fillMaxWidth(),
        )

        OutlinedTextField(
            value = portText,
            onValueChange = {
                portText = it
                validationError = null
            },
            label = { Text("FastAPI Port") },
            keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Number),
            singleLine = true,
            modifier = Modifier.fillMaxWidth(),
        )

        OutlinedTextField(
            value = tokenInput,
            onValueChange = { tokenInput = it },
            label = { Text("Enter New LAN API Token (SMOKE_API_TOKEN)") },
            placeholder = { Text(if (uiState.tokenStatusText.startsWith("Configured")) "Saved securely in Keystore (leave blank to keep)" else "Required when laptop is in LAN mode") },
            visualTransformation = PasswordVisualTransformation(),
            singleLine = true,
            modifier = Modifier.fillMaxWidth(),
        )

        Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
            Text(
                text = "Stored Token: ${uiState.tokenStatusText}",
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
            if (uiState.tokenStatusText.startsWith("Configured")) {
                OutlinedButton(onClick = onClearToken) {
                    Text("Clear Token")
                }
            }
        }

        Text("Camera Capture Resolution", style = MaterialTheme.typography.labelLarge)
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            CameraResolutionPreset.entries.forEach { preset ->
                FilterChip(
                    selected = selectedResolution == preset,
                    onClick = { selectedResolution = preset },
                    label = { Text(preset.label.substringBefore(" (")) },
                )
            }
        }

        Text("JPEG Quality: $jpegQuality", style = MaterialTheme.typography.labelLarge)
        Slider(
            value = jpegQuality.toFloat(),
            onValueChange = { jpegQuality = it.roundToInt() },
            valueRange = 50f..95f,
            steps = 8,
        )

        Text("Upload Frame Rate Cap: $uploadFps FPS", style = MaterialTheme.typography.labelLarge)
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            listOf(5, 8, 10, 12).forEach { fps ->
                FilterChip(
                    selected = uploadFps == fps,
                    onClick = { uploadFps = fps },
                    label = { Text("$fps FPS") },
                )
            }
        }

        Text("HTTP Timeout: $timeoutSeconds seconds", style = MaterialTheme.typography.labelLarge)
        Slider(
            value = timeoutSeconds.toFloat(),
            onValueChange = { timeoutSeconds = it.roundToInt() },
            valueRange = 2f..15f,
            steps = 12,
        )

        Text("Preferred AI Results Stream", style = MaterialTheme.typography.labelLarge)
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            StreamDisplayMode.entries.forEach { mode ->
                FilterChip(
                    selected = preferredMode == mode,
                    onClick = { preferredMode = mode },
                    label = { Text(mode.label) },
                )
            }
        }

        validationError?.let { err ->
            Text(err, color = StatusCoralRed, style = MaterialTheme.typography.bodySmall)
        }

        Button(
            onClick = {
                val parsedPort = portText.trim().toIntOrNull()
                if (parsedPort == null) {
                    validationError = "Port must be an integer between 1 and 65535."
                    return@Button
                }
                val urlRes = NetworkValidator.buildBaseUrl(ipText, parsedPort)
                urlRes.onFailure { err ->
                    validationError = err.message
                    return@Button
                }
                val updated = s.copy(
                    serverIp = ipText.trim(),
                    port = parsedPort,
                    resolution = selectedResolution,
                    jpegQuality = jpegQuality,
                    uploadFps = uploadFps,
                    timeoutSeconds = timeoutSeconds,
                    preferredDisplayMode = preferredMode,
                )
                val submittedToken = tokenInput.trim().takeIf { it.isNotEmpty() }
                tokenInput = "" // Clear plaintext field right after saving
                onSaveAndReconnect(updated, submittedToken)
            },
            modifier = Modifier.fillMaxWidth(),
        ) {
            Text("Save & Reconnect to Laptop")
        }
    }
}
