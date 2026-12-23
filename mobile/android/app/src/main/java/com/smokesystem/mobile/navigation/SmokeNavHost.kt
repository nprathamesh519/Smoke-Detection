package com.smokesystem.mobile.navigation

import androidx.compose.foundation.layout.padding
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.CameraAlt
import androidx.compose.material.icons.filled.Home
import androidx.compose.material.icons.filled.Settings
import androidx.compose.material.icons.filled.Visibility
import androidx.compose.material3.Icon
import androidx.compose.material3.NavigationBar
import androidx.compose.material3.NavigationBarItem
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.remember
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.platform.LocalContext
import androidx.lifecycle.compose.LocalLifecycleOwner
import androidx.navigation.NavGraph.Companion.findStartDestination
import androidx.navigation.compose.NavHost
import androidx.navigation.compose.composable
import androidx.navigation.compose.currentBackStackEntryAsState
import androidx.navigation.compose.rememberNavController
import com.smokesystem.mobile.camera.CameraManager
import com.smokesystem.mobile.ui.camera.LiveCameraScreen
import com.smokesystem.mobile.ui.home.HomeScreen
import com.smokesystem.mobile.ui.results.AiResultsScreen
import com.smokesystem.mobile.ui.settings.SettingsScreen
import com.smokesystem.mobile.viewmodel.SmokeViewModel

enum class SmokeDestination(
    val route: String,
    val label: String,
    val icon: ImageVector,
) {
    HOME("home", "Home", Icons.Default.Home),
    CAMERA("camera", "Camera", Icons.Default.CameraAlt),
    RESULTS("results", "AI Results", Icons.Default.Visibility),
    SETTINGS("settings", "Settings", Icons.Default.Settings),
}

@Composable
fun SmokeNavHost(viewModel: SmokeViewModel) {
    val context = LocalContext.current
    val activityLifecycleOwner = LocalLifecycleOwner.current
    val cameraManager = remember { CameraManager(context) }

    val navController = rememberNavController()
    val uiState by viewModel.uiState.collectAsState()
    val latestBitmap by viewModel.latestBitmap.collectAsState()
    val navBackStackEntry by navController.currentBackStackEntryAsState()
    val currentRoute = navBackStackEntry?.destination?.route

    DisposableEffect(Unit) {
        onDispose {
            cameraManager.release()
        }
    }

    LaunchedEffect(uiState.telemetry.streamingActive, currentRoute) {
        if (!uiState.telemetry.streamingActive) {
            cameraManager.stopFrameCapture()
            if (currentRoute != SmokeDestination.CAMERA.route) {
                cameraManager.unbind()
            }
        }
    }

    fun navigateSingleTop(route: String) {
        navController.navigate(route) {
            popUpTo(navController.graph.findStartDestination().id) {
                saveState = true
            }
            launchSingleTop = true
            restoreState = true
        }
    }

    Scaffold(
        bottomBar = {
            NavigationBar {
                SmokeDestination.entries.forEach { dest ->
                    NavigationBarItem(
                        selected = currentRoute == dest.route,
                        onClick = { navigateSingleTop(dest.route) },
                        icon = { Icon(dest.icon, contentDescription = dest.label) },
                        label = { Text(dest.label) },
                    )
                }
            }
        },
    ) { innerPadding ->
        NavHost(
            navController = navController,
            startDestination = SmokeDestination.HOME.route,
            modifier = Modifier.padding(innerPadding),
        ) {
            composable(SmokeDestination.HOME.route) {
                HomeScreen(
                    uiState = uiState,
                    onConnectClick = { viewModel.connectToLaptop() },
                    onOpenCameraClick = { navigateSingleTop(SmokeDestination.CAMERA.route) },
                    onOpenSettingsClick = { navigateSingleTop(SmokeDestination.SETTINGS.route) },
                )
            }
            composable(SmokeDestination.CAMERA.route) {
                LiveCameraScreen(
                    uiState = uiState,
                    cameraManager = cameraManager,
                    bindingLifecycleOwner = activityLifecycleOwner,
                    onStartStreaming = { onReady -> viewModel.startStreamingSession(onReady) },
                    onStopStreaming = { viewModel.stopStreamingSession() },
                    onJpegCaptured = { bytes -> viewModel.onJpegFrameCaptured(bytes) },
                    onCaptureFpsUpdated = { fps -> viewModel.onCaptureFpsUpdated(fps) },
                    onUpdateSettingsOnly = { res, fps ->
                        viewModel.saveSettingsOnly(
                            uiState.settings.copy(resolution = res, uploadFps = fps),
                            newToken = null,
                        )
                    },
                    onCameraControlsChanged = { hasFlash, flashEnabled, isFront ->
                        viewModel.updateCameraControlsState(hasFlash, flashEnabled, isFront)
                    },
                )
            }
            composable(SmokeDestination.RESULTS.route) {
                AiResultsScreen(
                    uiState = uiState,
                    latestBitmap = latestBitmap,
                    onStartResultStream = { mode -> viewModel.startResultStream(mode) },
                    onStopResultStream = { viewModel.stopResultStream() },
                    onToggleEnhancement = { enabled -> viewModel.toggleBackendEnhancement(enabled) },
                )
            }
            composable(SmokeDestination.SETTINGS.route) {
                SettingsScreen(
                    uiState = uiState,
                    onSaveAndReconnect = { settings, token -> viewModel.saveSettingsAndReconnect(settings, token) },
                    onClearToken = { viewModel.clearToken() },
                )
            }
        }
    }
}
