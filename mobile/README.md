# SmokeVision AI — Android Mobile Client (Phase 7)

Native Kotlin Android application located at `mobile/android/` for live camera capture and local Wi-Fi integration with the Windows laptop FastAPI + `SmokeNet-Lite` GPU server.

## 1. Technology & SDK Specifications

- **Package ID:** `com.smokesystem.mobile`
- **Minimum Android SDK:** **API 26 (Android 8.0 Oreo)**
- **Compile / Target SDK:** **API 35 (Android 15)**
- **UI & Architecture:** Jetpack Compose (Material 3), Navigation Compose, ViewModel, `StateFlow`, Kotlin Coroutines, Lifecycle-aware `ProcessLifecycleOwner`
- **Camera & Networking:** Jetpack CameraX (`1.4.0` — `Preview` + `ImageAnalysis`), OkHttp (`4.12.0`), Android Keystore `EncryptedSharedPreferences` (`security-crypto`)
- **Zero On-Device AI:** All CNN inference stays on the laptop's NVIDIA GTX 1650 GPU (`SmokeNet-Lite` FP32). No camera frames are sent to Supabase or external cloud services.

## 2. Opening & Building in Android Studio

1. Install **Android Studio** (Ladybug / Koala or newer) with **Android SDK Platform 35**, **Build-Tools 35**, and **JDK 17**.
2. Open `C:\Users\prath\OneDrive\Desktop\Smoke\mobile\android` as an existing project in Android Studio and allow Gradle Sync to download dependencies (`Gradle 8.9`, AGP `8.7.2`).
3. Or build and run unit tests from PowerShell once Gradle / Android SDK (`ANDROID_HOME`) is installed:

```powershell
cd C:\Users\prath\OneDrive\Desktop\Smoke\mobile\android

# Generate Gradle wrapper (or run `gradle wrapper` once if gradlew.bat isn't present yet)
gradle wrapper --gradle-version 8.9

# Run JVM Android unit tests
.\gradlew.bat testDebugUnitTest

# Build debug APK
.\gradlew.bat assembleDebug

# Expected APK output path once built:
# mobile\android\app\build\outputs\apk\debug\app-debug.apk
```

### Installing the Debug APK on an Android Phone

```powershell
adb install -r .\app\build\outputs\apk\debug\app-debug.apk
```

*(Enable **Developer options -> USB debugging** on the phone, or run directly from Android Studio's **Run** button.)*

## 3. Connecting Laptop & Smartphone Over Local Wi-Fi

### Step A — Start Laptop FastAPI Server in LAN Mode

1. Create `.env` in `C:\Users\prath\OneDrive\Desktop\Smoke\.env` (copy from `.env.example`):
   ```env
   SMOKE_LAN_MODE=true
   SMOKE_API_TOKEN=your-strong-random-token-here
   ```
2. Set your Windows Wi-Fi connection profile to **Private** (`Settings -> Network & Internet -> Wi-Fi`).
3. Allow TCP port `8000` on the **Private** Windows Firewall profile:
   ```powershell
   New-NetFirewallRule -DisplayName "SmokeSystem FastAPI LAN" -Direction Inbound -Protocol TCP -LocalPort 8000 -Profile Private -Action Allow
   ```
4. Start the backend and Streamlit dashboard in two PowerShell terminals:
   ```powershell
   .\venv\Scripts\python.exe main.py --mode backend
   .\venv\Scripts\python.exe main.py --mode dashboard
   ```
5. Find your laptop's Wi-Fi IPv4 address using `ipconfig` (or call `http://127.0.0.1:8000/api/system/status` and inspect `lan_ipv4`).

### Step B — Connect & Stream from SmokeVision AI

1. Connect your Android phone to the **exact same Wi-Fi SSID** as the laptop.
2. Open **SmokeVision AI** -> **Settings**.
3. Enter your laptop's LAN IPv4 address (e.g. `192.168.1.25`), port `8000`, and paste `SMOKE_API_TOKEN`. The token is encrypted via Android Keystore (`EncryptedSharedPreferences`) and is never displayed in plain text again.
4. Tap **Save & Reconnect to Laptop** (calls `/health` -> `/api/system/status` -> `/api/model/status`).
5. On the **Camera** tab, grant **Camera** permission when prompted, tap **Start Streaming**, then switch to **AI Results** (or view live streams in Streamlit on the laptop).

## 4. Permissions Rationale

- **`CAMERA`:** Captures frames only when you tap **Start Streaming**; a red `TRANSMITTING LIVE` badge stays visible while uploading. If denied, open **Android App Info -> Permissions -> Camera** (button provided in-app).
- **`INTERNET` & `ACCESS_NETWORK_STATE`:** Required to verify Wi-Fi state and communicate with the laptop server. Microphone, GPS location, contacts, and external storage permissions are NOT requested.

## 5. Security & Future HTTPS Configuration

- Debug builds use `src/debug/res/xml/network_security_config.xml` to allow runtime-typed local `192.168.x.x` HTTP testing. Release builds default to `cleartextTrafficPermitted="false"` (`src/main/res/xml/network_security_config.xml`).
- To enable HTTPS for production/field use, front FastAPI on localhost (`127.0.0.1:8000`) with Caddy or Nginx carrying a local CA certificate, install the local root CA onto Android, and update `ApiClient` / `NetworkValidator` URL schemes from `http://` to `https://`.

## 6. Troubleshooting

| Symptom | Cause / Fix |
| --- | --- |
| `Laptop backend is unreachable` | Verify phone and laptop share the same Wi-Fi, confirm `SMOKE_LAN_MODE=true`, and verify Windows Firewall allows TCP `8000` on Private Wi-Fi. |
| `Authentication failed (401)` | Token in Android Settings does not match `SMOKE_API_TOKEN` in `.env`. Re-enter token in Settings. |
| `Authentication failed (503)` | `SMOKE_LAN_MODE=true` is active without `SMOKE_API_TOKEN` configured in `.env`. |
| `MODEL NOT READY` | Check laptop has `checkpoints/best_model.pth` loaded via `GET /api/model/status`. |
| Stream stutters or frames drop | Lower upload FPS from `10` to `5` or `8` in Camera/Settings, or reduce JPEG quality (`80` -> `70`). |
