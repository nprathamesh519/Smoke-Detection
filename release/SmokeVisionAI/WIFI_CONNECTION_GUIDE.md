# Local Wi-Fi Connection Guide

1. **Ensure Shared Private Wi-Fi:** Connect both your Windows laptop and Android smartphone to the **same Wi-Fi network** (router AP/client isolation must be OFF).
2. **Set Windows Network Profile to Private:** `Windows Settings -> Network & Internet -> Wi-Fi -> Current network -> Private`.
3. **Create `.env` in project root (`C:\Users\prath\OneDrive\Desktop\Smoke\.env`):**
   ```env
   SMOKE_LAN_MODE=true
   SMOKE_API_TOKEN=replace-with-a-strong-random-secret
   ```
   *(Never commit `.env`, hardcode tokens in code, or expose port `8000` publicly to the internet.)*
4. **Allow Private Firewall Traffic (Admin PowerShell):**
   ```powershell
   New-NetFirewallRule -DisplayName "SmokeSystem FastAPI LAN" -Direction Inbound -Protocol TCP -LocalPort 8000 -Profile Private -Action Allow
   ```
5. **Find Laptop IPv4 Address:** Start `.\venv\Scripts\python.exe main.py --mode backend` and read `lan_ipv4=...` in console logs, run `ipconfig`, or open `http://127.0.0.1:8000/api/system/status`.
6. **Connect from Android (`SmokeVision AI`):**
   - Open **Settings** -> enter Laptop LAN IPv4 (e.g. `192.168.x.x`), Port `8000`, and your `SMOKE_API_TOKEN`.
   - Tap **Save & Reconnect to Laptop**. The token is stored encrypted via Android Keystore (`EncryptedSharedPreferences`) and is never displayed again in plaintext.
