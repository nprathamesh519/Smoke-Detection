# SmokeVision AI — Deliverable Release Package

**AI-Based See Through Smoke System**

This folder holds clean, secret-free documentation and setup guides for deploying the laptop GPU inference server, Streamlit dashboard, and Android mobile client (`com.smokesystem.mobile`).

## Package Contents

- `ANDROID_INSTALLATION_GUIDE.md` — Installing official Android Studio + SDK Platform 35, building `app-debug.apk`, and installing via ADB
- `LAPTOP_SERVER_SETUP_GUIDE.md` — Windows Python `3.11.9` + GTX 1650 CUDA server startup, paging-file fix, and Streamlit dashboard
- `WIFI_CONNECTION_GUIDE.md` — Enabling `SMOKE_LAN_MODE=true`, setting `SMOKE_API_TOKEN`, finding Wi-Fi IPv4, and Private Firewall setup
- `API_DOCUMENTATION.md` — Complete verified FastAPI endpoint & MJPEG wire contract
- `DEMO_WORKFLOW.md` — Step-by-step live demonstration runbook
- `KNOWN_LIMITATIONS.md` — Physical, hardware, network, and pending build/device limitations

## Current Release Build Status

- **Laptop Backend & Model (`checkpoints/best_model.pth`, `SmokeNet-Lite` FP32):** Verified and operational (`NVIDIA GeForce GTX 1650`).
- **Android APK (`app-debug.apk`):** **NOT INCLUDED / NOT YET BUILT** because Android Studio, Android SDK Platform 35, Build Tools, and `gradle`/`adb` are not yet installed on this host. Follow `ANDROID_INSTALLATION_GUIDE.md` to generate and install `mobile/android/app/build/outputs/apk/debug/app-debug.apk`.
- **Security Guarantee:** Zero `.env` files, API tokens, credentials, datasets, or caches are bundled in this release folder.
