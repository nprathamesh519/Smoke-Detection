package com.smokesystem.mobile

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.lifecycle.ProcessLifecycleOwner
import androidx.lifecycle.ViewModelProvider
import com.smokesystem.mobile.navigation.SmokeNavHost
import com.smokesystem.mobile.network.AndroidNetworkChecker
import com.smokesystem.mobile.repository.SmokeRepository
import com.smokesystem.mobile.ui.theme.SmokeVisionTheme
import com.smokesystem.mobile.utils.EncryptedCredentialStore
import com.smokesystem.mobile.viewmodel.SmokeViewModel
import com.smokesystem.mobile.viewmodel.SmokeViewModelFactory

class MainActivity : ComponentActivity() {
    private var repository: SmokeRepository? = null

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()

        val repo = SmokeRepository(
            store = EncryptedCredentialStore(applicationContext),
            networkChecker = AndroidNetworkChecker(applicationContext),
        )
        repository = repo
        ProcessLifecycleOwner.get().lifecycle.addObserver(repo)

        val viewModel = ViewModelProvider(
            this,
            SmokeViewModelFactory(repo),
        )[SmokeViewModel::class.java]

        setContent {
            SmokeVisionTheme {
                SmokeNavHost(viewModel = viewModel)
            }
        }
    }

    override fun onDestroy() {
        repository?.let { repo ->
            ProcessLifecycleOwner.get().lifecycle.removeObserver(repo)
        }
        super.onDestroy()
    }
}
