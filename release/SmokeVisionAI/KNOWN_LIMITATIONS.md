# Known Limitations — SmokeVision AI

1. **Android APK & Physical Phone Pending Host Toolchain:** Android Studio, Android SDK Platform 35, Build-Tools, `adb`, and `gradle` CLI are not yet installed on the build laptop, so `app-debug.apk` has not been built and real physical-phone tests are pending.
2. **Physical Smoke Penetration Limits:** `SmokeNet-Lite` is a single-frame RGB dehazing/restoration CNN trained on RESIDE ITS + HCGAN pairs. It cannot see through completely opaque smoke or recover blocked background details not present in the captured sensor light.
3. **Bright Dense Smoke Color / Luma Shift:** As measured in Phase 5 qualitative analysis (`8/16` flagged bright real-smoke samples) and Phase 8 (`-13.41` to `-29.09` luma shift), dense bright smoke regions may darken. Always retain the Original feed and use the enhancement switch conservatively.
4. **GTX 1650 Throughput Ceiling:** With 4 GB VRAM and FP32 precision (no Tensor Cores on TU117), 720p streaming sustains ~`10–17 FPS` rather than `30 FPS`. Recommended Android upload rate is `8–10 FPS` at `1280×720` (`Q=80`).
5. **8 GB Windows Laptop Memory / Pagefile:** Heavy background apps (~90% RAM used) can trigger `WinError 1455` when mapping PyTorch CUDA DLLs (`cufft64_11.dll`). Closing background apps or setting a larger fixed Windows paging file (`16384–32768 MB`) resolves this.
