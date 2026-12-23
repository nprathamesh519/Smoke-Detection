import React, { useEffect, useState } from 'react';
import { motion } from 'framer-motion';
import {
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Cloud,
  HardDrive,
  KeyRound,
  RefreshCw,
  Server,
  Sliders,
} from 'lucide-react';
import { StatusPill } from '../components/StatusPill';
import {
  getApiBaseUrl,
  hasApiToken,
  resetApiBaseUrl,
  setApiBaseUrl,
  setApiToken,
  systemApi,
} from '../services/api';
import type {
  BackendLifecycleState,
  GpuStatusResponse,
  PipelineConfigState,
  StorageStatusResponse,
  SystemStatusResponse,
} from '../types/api';

interface SettingsProps {
  systemStatus: SystemStatusResponse | null;
  gpuStatus: GpuStatusResponse | null;
  storageStatus: StorageStatusResponse | null;
  serverConnected: boolean | null;
  lifecycleState: BackendLifecycleState;
  startupMessage: string;
  lastConnectedAt: string | null;
  startupDurationMs: number | null;
  connectionError: string | null;
  retrying: boolean;
  onRefreshAll: () => Promise<void>;
  onStorageUpdated: (next: StorageStatusResponse) => void;
}

export const Settings: React.FC<SettingsProps> = ({
  systemStatus,
  gpuStatus,
  storageStatus,
  serverConnected,
  lifecycleState,
  startupMessage,
  lastConnectedAt,
  startupDurationMs,
  connectionError,
  retrying,
  onRefreshAll,
  onStorageUpdated,
}) => {
  const [serverUrl, setServerUrl] = useState(getApiBaseUrl());
  const [tokenInput, setTokenInput] = useState('');
  const [tokenSaved, setTokenSaved] = useState(hasApiToken());
  const [testingConn, setTestingConn] = useState(false);
  const [connMessage, setConnMessage] = useState<string | null>(null);
  const [checkingCloud, setCheckingCloud] = useState(false);
  const [cloudCheckedMsg, setCloudCheckedMsg] = useState<string | null>(null);
  const [showAdvanced, setShowAdvanced] = useState(false);
  const [aiConfig, setAiConfig] = useState<PipelineConfigState | null>(null);

  useEffect(() => {
    if (serverConnected === false) return;
    void systemApi
      .getDetectionStatus()
      .then((res) => setAiConfig(res.config))
      .catch(() => {});
  }, [serverConnected]);

  const updateAiPatch = async (patch: Parameters<typeof systemApi.updateDetectionConfig>[0]) => {
    try {
      const res = await systemApi.updateDetectionConfig(patch);
      setAiConfig(res.config);
      setConnMessage('AI pipeline settings updated.');
    } catch (err) {
      setConnMessage(
        err instanceof Error ? err.message : 'Could not update AI pipeline settings.'
      );
    }
  };

  const handleSaveServerUrl = async () => {
    setTestingConn(true);
    setConnMessage(null);
    const updated = setApiBaseUrl(serverUrl);
    setServerUrl(updated);
    await onRefreshAll();
    setTestingConn(false);
    setConnMessage(`Server address updated to ${updated}`);
  };

  const handleSaveToken = (e: React.FormEvent) => {
    e.preventDefault();
    setApiToken(tokenInput);
    setTokenSaved(hasApiToken());
    setTokenInput('');
    setConnMessage(
      hasApiToken()
        ? 'Security token saved for this browser session (masked).'
        : 'Security token cleared.'
    );
  };

  const handleClearToken = () => {
    setApiToken('');
    setTokenSaved(false);
    setTokenInput('');
    setConnMessage('Security token cleared.');
  };

  const handleCheckCloudBackup = async () => {
    setCheckingCloud(true);
    setCloudCheckedMsg(null);
    try {
      const updated = await systemApi.getStorageStatus(true);
      onStorageUpdated(updated);
      setCloudCheckedMsg(
        updated.bucket_exists
          ? 'Cloud backup bucket is reachable.'
          : 'Cloud backup is not configured. Your AI system can still work normally using local storage.'
      );
    } catch {
      setCloudCheckedMsg(
        'Could not check cloud backup right now. Local storage continues working normally.'
      );
    } finally {
      setCheckingCloud(false);
    }
  };

  const cloudReady = Boolean(
    storageStatus?.supabase_configured && storageStatus?.bucket_exists
  );

  return (
    <motion.div
      initial={{ opacity: 0, y: 8 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.2 }}
      className="space-y-6"
    >
      <div>
        <h2 className="text-2xl font-bold text-slate-900">Settings</h2>
        <p className="mt-1 text-sm text-slate-600">
          Manage server connection, optional Wi-Fi security token, and verify
          local storage or optional cloud backup.
        </p>
      </div>

      {connMessage && (
        <div className="rounded-2xl border border-blue-200 bg-blue-50 px-4 py-3 text-xs font-medium text-blue-900 flex items-center gap-2">
          <CheckCircle2 className="h-4 w-4 text-blue-600 shrink-0" />
          <span>{connMessage}</span>
        </div>
      )}

      {/* Server & Token Cards */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="ice-card rounded-2xl p-6 space-y-4">
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-2.5">
              <Server className="h-5 w-5 text-blue-600" />
              <h3 className="text-base font-semibold text-slate-900">
                AI Server Connection
              </h3>
            </div>
            <StatusPill
              label={
                lifecycleState === 'AI_MODELS_READY'
                  ? 'Online'
                  : lifecycleState === 'AI_MODELS_LOADING'
                    ? 'AI Models Loading'
                    : lifecycleState === 'AI_MODEL_ERROR' || lifecycleState === 'BACKEND_ERROR'
                      ? 'Error'
                      : lifecycleState === 'BACKEND_STARTING'
                        ? 'Starting'
                        : lifecycleState === 'BACKEND_READY'
                          ? 'Online'
                          : 'Offline'
              }
              tone={
                lifecycleState === 'AI_MODELS_READY' || lifecycleState === 'BACKEND_READY'
                  ? 'success'
                  : lifecycleState === 'BACKEND_OFFLINE' ||
                      lifecycleState === 'AI_MODEL_ERROR' ||
                      lifecycleState === 'BACKEND_ERROR'
                    ? 'error'
                    : 'info'
              }
            />
          </div>

          <div className="ice-panel rounded-xl p-3.5 space-y-1.5 text-xs">
            <div className="flex items-center justify-between gap-2">
              <span className="text-slate-600">Startup State</span>
              <span className="font-semibold text-slate-900 text-right">{startupMessage}</span>
            </div>
            <div className="flex items-center justify-between gap-2">
              <span className="text-slate-600">Hardware / GPU</span>
              <span className="font-semibold text-slate-900 text-right">
                {gpuStatus?.cuda_available
                  ? `${gpuStatus.device_name || 'NVIDIA GPU'} • CUDA Ready (${gpuStatus.free_vram_mb?.toFixed(0) ?? '?'} / ${gpuStatus.total_vram_mb?.toFixed(0) ?? '?'} MB free)`
                  : serverConnected
                    ? 'CPU Fallback (CUDA Unavailable)'
                    : 'Waiting for backend'}
              </span>
            </div>
            <div className="flex items-center justify-between gap-2">
              <span className="text-slate-600">SmokeNet-Lite</span>
              <span className="font-semibold text-slate-900">
                {systemStatus?.model?.loaded ? 'Ready' : serverConnected ? 'Not Ready' : 'Waiting'}
              </span>
            </div>
            <div className="flex items-center justify-between gap-2">
              <span className="text-slate-600">YOLOv8n Person Detector</span>
              <span className="font-semibold text-slate-900">
                {aiConfig?.person_detector?.loaded
                  ? `Ready (${aiConfig.person_detector.device})`
                  : aiConfig?.person_detector
                    ? 'Lazy-Ready (Loads on First Frame)'
                    : 'Waiting'}
              </span>
            </div>
            <div className="flex items-center justify-between gap-2">
              <span className="text-slate-600">YuNet Face Detector</span>
              <span className="font-semibold text-slate-900">
                {aiConfig?.face_detector?.loaded
                  ? 'Ready'
                  : aiConfig?.face_detector
                    ? 'Lazy-Ready (Mode 3)'
                    : 'Waiting'}
              </span>
            </div>
            <div className="flex items-center justify-between gap-2">
              <span className="text-slate-600">Startup Duration</span>
              <span className="font-mono text-slate-800">
                {startupDurationMs !== null ? `${(startupDurationMs / 1000).toFixed(2)}s` : 'Not reported'}
              </span>
            </div>
            <div className="flex items-center justify-between gap-2">
              <span className="text-slate-600">Last Connected</span>
              <span className="font-mono text-slate-800">
                {lastConnectedAt || 'Never in this session'}
              </span>
            </div>
          </div>

          {!serverConnected && connectionError && (
            <div className="rounded-xl border border-amber-200 bg-amber-50 p-3 text-xs text-amber-900 space-y-1">
              <p className="font-semibold">{connectionError}</p>
              <p>
                Run <code className="font-mono">start_smokevision.bat</code> in the project folder. This page retries automatically — no manual refresh needed.
              </p>
            </div>
          )}

          <div className="space-y-2">
            <label
              htmlFor="server-url-input"
              className="text-xs font-medium text-slate-700"
            >
              Laptop Backend Address (automatic same-origin by default)
            </label>
            <input
              id="server-url-input"
              type="url"
              value={serverUrl}
              onChange={(e) => setServerUrl(e.target.value)}
              placeholder={typeof window !== 'undefined' ? window.location.origin : ''}
              className="w-full rounded-xl border border-slate-300 px-3.5 py-2 text-sm focus:border-blue-500 focus:outline-hidden"
            />
            {systemStatus?.lan_ipv4 && systemStatus?.port && (
              <p className="text-xs text-slate-500">
                Detected Laptop Wi-Fi IP for Android phone:{' '}
                <code className="font-mono text-blue-700">
                  http://{systemStatus.lan_ipv4}:{systemStatus.port}
                </code>
              </p>
            )}
          </div>

          <div className="flex flex-wrap gap-2">
            <button
              type="button"
              disabled={testingConn || retrying}
              onClick={() => void handleSaveServerUrl()}
              className="inline-flex items-center gap-2 rounded-xl bg-blue-600 px-4 py-2 text-xs font-semibold text-white hover:bg-blue-700 disabled:bg-slate-300 transition"
            >
              <RefreshCw className={`h-3.5 w-3.5 ${(testingConn || retrying) ? 'animate-spin' : ''}`} />
              Save & Test Connection
            </button>
            <button
              type="button"
              disabled={retrying}
              onClick={() => {
                const originUrl = resetApiBaseUrl();
                setServerUrl(originUrl);
                void onRefreshAll();
              }}
              className="inline-flex items-center gap-2 rounded-xl border border-slate-200 bg-white px-4 py-2 text-xs font-semibold text-slate-700 hover:bg-slate-50 disabled:opacity-50 transition"
            >
              Use Same-Origin
            </button>
            <button
              type="button"
              disabled={retrying}
              onClick={() => void onRefreshAll()}
              className="inline-flex items-center gap-2 rounded-xl border border-slate-200 bg-white px-4 py-2 text-xs font-semibold text-slate-700 hover:bg-slate-50 disabled:opacity-50 transition"
            >
              Retry Connection
            </button>
          </div>
        </div>

        <form onSubmit={handleSaveToken} className="ice-card rounded-2xl p-6 space-y-4">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2.5">
              <KeyRound className="h-5 w-5 text-blue-600" />
              <h3 className="text-base font-semibold text-slate-900">
                Wi-Fi API Security Token
              </h3>
            </div>
            <StatusPill
              label={tokenSaved ? 'Token Set' : systemStatus?.token_required ? 'Required' : 'Optional Locally'}
              tone={tokenSaved ? 'success' : systemStatus?.token_required ? 'warning' : 'neutral'}
            />
          </div>

          <p className="text-xs text-slate-600">
            Required only when the backend runs in LAN Wi-Fi mode. Tokens are
            stored masked in your active browser session only.
          </p>

          <input
            type="password"
            value={tokenInput}
            onChange={(e) => setTokenInput(e.target.value)}
            placeholder={tokenSaved ? '•••••••••••• (saved for this session)' : 'Enter X-API-Token'}
            autoComplete="off"
            className="w-full rounded-xl border border-slate-300 px-3.5 py-2 text-sm focus:border-blue-500 focus:outline-hidden"
          />

          <div className="flex flex-wrap gap-2">
            <button
              type="submit"
              className="rounded-xl bg-blue-600 px-4 py-2 text-xs font-semibold text-white hover:bg-blue-700 transition"
            >
              Save Token
            </button>
            {tokenSaved && (
              <button
                type="button"
                onClick={handleClearToken}
                className="rounded-xl border border-slate-200 bg-white px-4 py-2 text-xs font-semibold text-slate-700 hover:bg-slate-50 transition"
              >
                Clear Token
              </button>
            )}
          </div>
        </form>
      </div>

      {/* AI Pipeline Modes & Module Toggles */}
      {aiConfig && (
        <section className="ice-card rounded-2xl p-6 space-y-5">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-2.5">
              <Sliders className="h-5 w-5 text-blue-600" />
              <div>
                <h3 className="text-base font-semibold text-slate-900">
                  AI Pipeline Mode & Modules
                </h3>
                <p className="text-xs text-slate-500">
                  Balance GTX 1650 speed vs complete person, face, and alert analysis
                </p>
              </div>
            </div>
            <button
              type="button"
              onClick={() => void systemApi.resetTracking()}
              className="rounded-xl border border-slate-200 bg-white px-3.5 py-1.5 text-xs font-semibold text-slate-700 hover:bg-slate-50 transition"
            >
              Reset Session Tracking
            </button>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
            {(
              [
                {
                  id: 'mode_1',
                  title: 'Mode 1 — Basic Visibility',
                  desc: 'SmokeNet-Lite haze & smoke reduction only',
                },
                {
                  id: 'mode_2',
                  title: 'Mode 2 — Human Detection',
                  desc: 'SmokeNet-Lite + YOLOv8n Person + Tracking + Alerts',
                },
                {
                  id: 'mode_3',
                  title: 'Mode 3 — Complete AI Analysis',
                  desc: 'Adds Face Detection & Face Crop Enhancement',
                },
              ] as const
            ).map((m) => (
              <button
                key={m.id}
                type="button"
                onClick={() => void updateAiPatch({ operating_mode: m.id })}
                className={`text-left rounded-xl border p-3.5 transition ${
                  aiConfig.operating_mode === m.id
                    ? 'border-blue-600 bg-blue-50/80'
                    : 'border-slate-200 bg-white hover:bg-slate-50'
                }`}
              >
                <p className="text-xs font-bold text-slate-900">{m.title}</p>
                <p className="mt-1 text-[11px] text-slate-600">{m.desc}</p>
              </button>
            ))}
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3">
            {(
              [
                {
                  key: 'smoke_enhancement_enabled',
                  label: 'Smoke Enhancement',
                  val: aiConfig.smoke_enhancement_enabled,
                },
                {
                  key: 'person_detection_enabled',
                  label: 'Person Detection (YOLOv8n)',
                  val: aiConfig.person_detection_enabled,
                },
                {
                  key: 'person_tracking_enabled',
                  label: 'People Tracking & Counting',
                  val: aiConfig.person_tracking_enabled,
                },
                {
                  key: 'face_detection_enabled',
                  label: 'Face Detection',
                  val: aiConfig.face_detection_enabled,
                },
                {
                  key: 'face_enhancement_enabled',
                  label: 'Face Crop Enhancement',
                  val: aiConfig.face_enhancement_enabled,
                },
                {
                  key: 'alerts_enabled',
                  label: 'Real-Time Alerts',
                  val: aiConfig.alerts_enabled,
                },
              ] as const
            ).map((item) => (
              <label
                key={item.key}
                className="flex items-center justify-between rounded-xl border border-slate-200 px-3.5 py-2.5 text-xs font-medium text-slate-800 cursor-pointer hover:bg-slate-50"
              >
                <span>{item.label}</span>
                <input
                  type="checkbox"
                  checked={item.val}
                  onChange={(e) =>
                    void updateAiPatch({ [item.key]: e.target.checked })
                  }
                  className="h-4 w-4 accent-blue-600"
                />
              </label>
            ))}
          </div>

          <div className="flex flex-wrap items-center gap-4 pt-1">
            <label className="text-xs font-medium text-slate-700">
              Person Detection Threshold:{' '}
              <strong className="text-blue-700">
                {(aiConfig.person_detector.confidence_threshold * 100).toFixed(0)}%
              </strong>
            </label>
            <input
              type="range"
              min={20}
              max={80}
              step={5}
              value={Math.round(aiConfig.person_detector.confidence_threshold * 100)}
              onChange={(e) =>
                void updateAiPatch({
                  confidence_threshold: Number(e.target.value) / 100,
                })
              }
              className="w-48 accent-blue-600"
            />
          </div>
        </section>
      )}

      {/* Storage Architecture Cards */}
      <section className="ice-card rounded-2xl p-6 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2.5">
            <HardDrive className="h-5 w-5 text-blue-600" />
            <h3 className="text-base font-semibold text-slate-900">
              Data Storage Architecture
            </h3>
          </div>
          <button
            type="button"
            disabled={checkingCloud || serverConnected === false}
            onClick={() => void handleCheckCloudBackup()}
            className="inline-flex items-center gap-2 rounded-xl border border-slate-200 bg-white px-3.5 py-1.5 text-xs font-semibold text-slate-700 hover:bg-slate-50 disabled:opacity-50 transition"
          >
            <Cloud className="h-3.5 w-3.5" />
            {checkingCloud ? 'Checking Cloud Backup...' : 'Check Cloud Backup'}
          </button>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
          <div className="ice-panel rounded-xl p-4 space-y-1">
            <p className="text-xs font-medium text-slate-500">Local Storage</p>
            <p className="text-sm font-bold text-slate-900">Ready</p>
            <p className="text-xs text-slate-600">
              {storageStatus?.local_storage?.disk_usage?.free_gb
                ? `${storageStatus.local_storage.disk_usage.free_gb.toFixed(1)} GB free`
                : 'Primary laptop SSD'}
            </p>
          </div>
          <div className="ice-panel rounded-xl p-4 space-y-1">
            <p className="text-xs font-medium text-slate-500">Training Datasets</p>
            <p className="text-sm font-bold text-slate-900">Available</p>
            <p className="text-xs text-slate-600">
              {storageStatus?.local_storage?.dataset_file_count ?? 0} verified local files
            </p>
          </div>
          <div className="ice-panel rounded-xl p-4 space-y-1">
            <p className="text-xs font-medium text-slate-500">Trained AI Model</p>
            <p className="text-sm font-bold text-slate-900">
              {systemStatus?.model?.trained ? 'Ready' : 'Checking'}
            </p>
            <p className="text-xs text-slate-600">
              {systemStatus?.model?.model_name ?? 'SmokeNet-Lite'} (FP32)
            </p>
          </div>
          <div className="ice-panel rounded-xl p-4 space-y-1">
            <p className="text-xs font-medium text-slate-500">Cloud Backup</p>
            <p className="text-sm font-bold text-slate-900">
              {cloudReady ? 'Ready' : 'Optional / Not Configured'}
            </p>
            <p className="text-xs text-slate-600">
              Never required for AI processing
            </p>
          </div>
        </div>

        <p className="text-xs text-slate-600">
          {cloudCheckedMsg ||
            (cloudReady
              ? 'Optional Supabase cloud backup is connected.'
              : 'Cloud backup is not configured. Your AI system can still work normally using local storage.')}
        </p>
      </section>

      {/* Advanced Technical Details (Hidden by default) */}
      <section className="ice-card rounded-2xl overflow-hidden">
        <button
          type="button"
          onClick={() => setShowAdvanced((v) => !v)}
          className="w-full px-6 py-4 flex items-center justify-between text-left hover:bg-slate-50 transition"
        >
          <div>
            <p className="text-sm font-semibold text-slate-900">
              Advanced System Information
            </p>
            <p className="text-xs text-slate-500">
              Technical diagnostics for developers and troubleshooting
            </p>
          </div>
          {showAdvanced ? (
            <ChevronUp className="h-4 w-4 text-slate-500" />
          ) : (
            <ChevronDown className="h-4 w-4 text-slate-500" />
          )}
        </button>

        {showAdvanced && (
          <div className="border-t border-slate-100 px-6 py-4 grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4 text-xs text-slate-700 bg-slate-50/40">
            <div>
              <p className="font-semibold text-slate-900">Model Runtime</p>
              <p>Device: {systemStatus?.model?.device ?? 'N/A'}</p>
              <p>Precision: {systemStatus?.model?.precision ?? 'FP32'}</p>
              <p>Load Count: {systemStatus?.model?.load_count ?? 'N/A'}</p>
              <p>Checkpoint: {systemStatus?.model?.checkpoint_path ?? 'N/A'}</p>
            </div>
            <div>
              <p className="font-semibold text-slate-900">GPU & Memory</p>
              <p>GPU: {gpuStatus?.device_name ?? 'CPU Fallback'}</p>
              <p>
                VRAM Free / Total:{' '}
                {gpuStatus?.free_vram_mb?.toFixed(0) ?? 'N/A'} /{' '}
                {gpuStatus?.total_vram_mb?.toFixed(0) ?? 'N/A'} MB
              </p>
              <p>PyTorch: {gpuStatus?.pytorch_version ?? 'N/A'}</p>
            </div>
            <div>
              <p className="font-semibold text-slate-900">Network Config</p>
              <p>LAN Mode: {systemStatus?.lan_mode ? 'Enabled' : 'Local Only'}</p>
              <p>Bind Host: {systemStatus?.bind_host ?? '127.0.0.1'}</p>
              <p>Port: {systemStatus?.port ?? 8000}</p>
            </div>
          </div>
        )}
      </section>
    </motion.div>
  );
};
