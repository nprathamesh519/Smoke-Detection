import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import tailwindcss from '@tailwindcss/vite';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const certPath = path.resolve(__dirname, 'certs/cert.pem');
const keyPath = path.resolve(__dirname, 'certs/key.pem');
const hasLocalCerts = fs.existsSync(certPath) && fs.existsSync(keyPath);

function resolveBackendTarget(): string {
  const fromEnv = process.env.VITE_BACKEND_PROXY_TARGET?.trim();
  if (fromEnv) return fromEnv;

  const runtimePath = path.resolve(__dirname, '../runtime/smokevision_runtime.json');
  if (fs.existsSync(runtimePath)) {
    try {
      const data = JSON.parse(fs.readFileSync(runtimePath, 'utf-8')) as {
        backend_host?: string;
        backend_port?: number;
      };
      if (data.backend_port) {
        return `http://${data.backend_host || '127.0.0.1'}:${data.backend_port}`;
      }
    } catch {
      // ignore malformed runtime file and fall back cleanly
    }
  }
  return 'http://127.0.0.1:8000';
}

const backendTarget = resolveBackendTarget();

export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    host: hasLocalCerts ? '0.0.0.0' : '127.0.0.1',
    port: 5173,
    https: hasLocalCerts
      ? {
          cert: fs.readFileSync(certPath),
          key: fs.readFileSync(keyPath),
        }
      : undefined,
    proxy: {
      '/health': { target: backendTarget, changeOrigin: true },
      '/api': { target: backendTarget, changeOrigin: true, ws: true },
      '/system': { target: backendTarget, changeOrigin: true },
      '/storage': { target: backendTarget, changeOrigin: true },
      '/model': { target: backendTarget, changeOrigin: true },
      '/camera': { target: backendTarget, changeOrigin: true },
      '/inference': { target: backendTarget, changeOrigin: true },
    },
  },
});
