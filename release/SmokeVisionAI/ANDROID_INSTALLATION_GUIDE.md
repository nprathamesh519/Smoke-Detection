# Android Installation Guide — SmokeVision AI

## 1. Host Prerequisites (Official Sources Only)

- **Java JDK 17:** Installed at `C:\Program Files\Eclipse Adoptium\jdk-17.0.18.8-hotspot` (set `JAVA_HOME`).
- **Android Studio:** Download officially from `https://developer.android.com/studio`.
- Inside **Android Studio -> Settings -> Languages & Frameworks -> Android SDK**:
  - **SDK Platforms:** Install **Android 15.0 (API 35)**.
  - **SDK Tools:** Install **Android SDK Build-Tools 35**, **Android SDK Platform-Tools (`adb`)**.
- **Environment Variables (PowerShell):**
  ```powershell
  [Environment]::SetEnvironmentVariable("JAVA_HOME", "C:\Program Files\Eclipse Adoptium\jdk-17.0.18.8-hotspot", "User")
  [Environment]::SetEnvironmentVariable("ANDROID_HOME", "$env:LOCALAPPDATA\Android\Sdk", "User")
  [Environment]::SetEnvironmentVariable("ANDROID_SDK_ROOT", "$env:LOCALAPPDATA\Android\Sdk", "User")
  $oldPath = [Environment]::GetEnvironmentVariable("Path", "User")
  [Environment]::SetEnvironmentVariable("Path", "$oldPath;$env:LOCALAPPDATA\Android\Sdk\platform-tools", "User")
  ```
  *(Open a new terminal after setting environment variables.)*

## 2. Build APK & Run Android Unit Tests

Project path: `C:\Users\prath\OneDrive\Desktop\Smoke\mobile\android` (uses AGP `8.7.2`, Kotlin `2.0.21`, Gradle `8.9`, minSdk `26`, compile/targetSdk `35`).

```powershell
cd C:\Users\prath\OneDrive\Desktop\Smoke\mobile\android

# Generate Gradle 8.9 wrapper (or let Android Studio Sync generate it)
gradle wrapper --gradle-version 8.9

# Run tests, lint, and build debug APK
.\gradlew.bat clean
.\gradlew.bat testDebugUnitTest
.\gradlew.bat lintDebug
.\gradlew.bat assembleDebug
```

Expected APK path after build:
`C:\Users\prath\OneDrive\Desktop\Smoke\mobile\android\app\build\outputs\apk\debug\app-debug.apk`

## 3. Install onto Android Smartphone (Android 8.0+ / API 26+)

1. Enable **Settings -> About phone -> Tap Build Number 7 times -> Developer options -> USB debugging**.
2. Connect phone via USB and accept the RSA debugging prompt on the phone screen.
3. Verify device and install APK:
   ```powershell
   adb devices
   adb install -r mobile\android\app\build\outputs\apk\debug\app-debug.apk
   ```
4. Grant **Camera** permission inside **SmokeVision AI** when prompted (used only while streaming).
