import React, { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import { motion } from 'framer-motion';
import {
  ArrowRight,
  Bell,
  Camera,
  CheckCircle2,
  Cloud,
  Cpu,
  Film,
  HardDrive,
  Server,
  Smartphone,
  Sparkles,
  Users,
  Video,
} from 'lucide-react';
import { QRCodeSVG } from 'qrcode.react';
import { StatusPill, type PillTone } from '../components/StatusPill';
import { systemApi } from '../services/api';
import type {
  AlertEventItem,
  DetectionStatusResponse,
  GpuStatusResponse,
  SavedResultItem,
  StorageStatusResponse,
  SystemStatusResponse,
} from '../types/api';

interface DashboardProps {
  systemStatus: SystemStatusResponse | null;
  gpuStatus: GpuStatusResponse | null;
  storageStatus: StorageStatusResponse | null;
  results: SavedResultItem[];
  serverConnected: boolean | null;
  onRefresh: () => void;
}

function formatBytes(bytes: number | null | undefined): string {
  if (!bytes || bytes <= 0) return '0 B';
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export const Dashboard: React.FC<DashboardProps> = ({
  systemStatus,
  gpuStatus,
  storageStatus,
  results,
  serverConnected,
  onRefresh,
}) => {
  const [detStatus, setDetStatus] = useState<DetectionStatusResponse | null>(null);
  const [recentAlerts, setRecentAlerts] = useState<AlertEventItem[]>([]);

  useEffect(() => {
    if (serverConnected === false) return;
    let active = true;
    void Promise.allSettled([
      systemApi.getDetectionStatus(),
      systemApi.getAlerts(3),
    ]).then(([dRes, aRes]) => {
      if (!active) return;
      if (dRes.status === 'fulfilled') setDetStatus(dRes.value);
      if (aRes.status === 'fulfilled') setRecentAlerts(aRes.value.alerts || []);
    });
    return () => {
      active = false;
    };
  }, [serverConnected, systemStatus]);

  const modelReady = Boolean(systemStatus?.model?.trained && systemStatus?.model?.loaded);
  const gpuReady = Boolean(gpuStatus?.cuda_available);
  const cameraActive = Boolean(systemStatus?.camera?.active);
  const localStorageReady =
    storageStatus?.local_storage?.structure_complete !== false &&
    Boolean(storageStatus);
  const cloudConfigured = Boolean(
    storageStatus?.supabase_configured && storageStatus?.bucket_exists
  );

  const statusCards: Array<{
    title: string;
    value: string;
    subtext: string;
    tone: PillTone;
    icon: React.ComponentType<{ className?: string }>;
  }> = [
    {
      title: 'AI Server',
      value:
        serverConnected === null
          ? 'Checking...'
          : serverConnected
            ? 'AI Server Connected'
            : 'AI Server Offline',
      subtext: serverConnected
        ? 'Ready to process videos and images'
        : 'Start the FastAPI backend to begin',
      tone: serverConnected ? 'success' : serverConnected === false ? 'error' : 'neutral',
      icon: Server,
    },
    {
      title: 'AI Model',
      value: modelReady ? 'AI Model Ready' : 'Not Loaded',
      subtext: systemStatus?.model?.model_name
        ? `${systemStatus.model.model_name} (Epoch ${systemStatus.model.epoch ?? 'N/A'})`
        : 'Trained on smoke & haze scenes',
      tone: modelReady ? 'success' : 'warning',
      icon: Sparkles,
    },
    {
      title: 'Graphics Card',
      value: gpuReady ? 'GPU Ready' : 'CPU Mode',
      subtext: gpuStatus?.device_name || 'Standard processor fallback',
      tone: gpuReady ? 'success' : 'info',
      icon: Cpu,
    },
    {
      title: 'Local Storage',
      value: localStorageReady ? 'Ready' : 'Checking',
      subtext: storageStatus?.local_storage?.disk_usage?.free_gb
        ? `${storageStatus.local_storage.disk_usage.free_gb.toFixed(1)} GB free on laptop SSD`
        : 'Primary storage on laptop SSD',
      tone: localStorageReady ? 'info' : 'neutral',
      icon: HardDrive,
    },
    {
      title: 'Camera',
      value: cameraActive ? 'Camera Streaming' : 'No Camera Streaming',
      subtext: cameraActive
        ? `${systemStatus?.camera?.frames_processed ?? 0} frames enhanced`
        : 'Ready when you start webcam or phone',
      tone: cameraActive ? 'success' : 'neutral',
      icon: Video,
    },
    {
      title: 'Cloud Backup',
      value: cloudConfigured ? 'Cloud Backup Ready' : 'Optional / Not Configured',
      subtext: cloudConfigured
        ? 'Private Supabase storage connected'
        : 'Your AI system works normally using local storage',
      tone: cloudConfigured ? 'success' : 'neutral',
      icon: Cloud,
    },
  ];

  return (
    <motion.div
      initial={{ opacity: 0, y: 8 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.2 }}
      className="space-y-8"
    >
      {/* Hero Card */}
      <section className="ice-card rounded-3xl p-6 sm:p-8 bg-gradient-to-br from-white via-white to-blue-50/70">
        <div className="flex flex-col lg:flex-row lg:items-center lg:justify-between gap-6">
          <div className="max-w-2xl space-y-3">
            <StatusPill
              label="Private Local Processing on Your Laptop"
              tone="info"
            />
            <h2 className="text-2xl sm:text-3xl font-bold tracking-tight text-slate-900">
              Welcome to SmokeVision AI
            </h2>
            <p className="text-sm sm:text-base text-slate-600 leading-relaxed">
              Improve the visibility of smoke-affected images and videos using our
              trained AI model. Everything runs privately on your laptop without
              uploading your videos to the internet.
            </p>
          </div>
          <div className="flex flex-wrap gap-3">
            <Link
              to="/improve-video"
              className="inline-flex items-center gap-2 rounded-xl bg-blue-600 px-5 py-3 text-sm font-semibold text-white shadow-sm hover:bg-blue-700 transition"
            >
              <Film className="h-4 w-4" />
              Choose a Video
            </Link>
            <Link
              to="/live-camera"
              className="inline-flex items-center gap-2 rounded-xl border border-blue-200 bg-white px-5 py-3 text-sm font-semibold text-blue-700 hover:bg-blue-50 transition"
            >
              <Camera className="h-4 w-4" />
              Open Camera
            </Link>
          </div>
        </div>
      </section>

      {/* Main Action Cards */}
      <section className="grid grid-cols-1 md:grid-cols-2 gap-6">
        <Link
          to="/improve-video"
          className="ice-card group rounded-2xl p-6 transition hover:border-blue-300 hover:shadow-md"
        >
          <div className="flex items-start justify-between gap-4">
            <div className="flex h-12 w-12 items-center justify-center rounded-2xl bg-blue-50 text-blue-600">
              <Film className="h-6 w-6" />
            </div>
            <ArrowRight className="h-5 w-5 text-slate-400 group-hover:text-blue-600 group-hover:translate-x-0.5 transition" />
          </div>
          <h3 className="mt-4 text-lg font-semibold text-slate-900">
            Improve a Video
          </h3>
          <p className="mt-1.5 text-sm text-slate-600">
            Select a saved video from your computer, let the AI reduce light
            smoke and haze, compare before & after, and download the result.
          </p>
        </Link>

        <Link
          to="/live-camera"
          className="ice-card group rounded-2xl p-6 transition hover:border-blue-300 hover:shadow-md"
        >
          <div className="flex items-start justify-between gap-4">
            <div className="flex h-12 w-12 items-center justify-center rounded-2xl bg-blue-50 text-blue-600">
              <Camera className="h-6 w-6" />
            </div>
            <ArrowRight className="h-5 w-5 text-slate-400 group-hover:text-blue-600 group-hover:translate-x-0.5 transition" />
          </div>
          <h3 className="mt-4 text-lg font-semibold text-slate-900">
            Use Laptop Camera
          </h3>
          <p className="mt-1.5 text-sm text-slate-600">
            Turn on your laptop webcam to view original and AI-enhanced live
            video side by side in real time.
          </p>
        </Link>
      </section>

      {/* Real System Status Grid */}
      <section className="space-y-4">
        <div className="flex items-center justify-between">
          <div>
            <h3 className="text-lg font-semibold text-slate-900">
              System Readiness
            </h3>
            <p className="text-xs text-slate-500">
              Live hardware, AI model, and local storage status
            </p>
          </div>
          <button
            type="button"
            onClick={onRefresh}
            className="rounded-xl border border-slate-200 bg-white px-3.5 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50 transition"
          >
            Refresh Status
          </button>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4">
          {statusCards.map((card) => {
            const Icon = card.icon;
            return (
              <div key={card.title} className="ice-card rounded-2xl p-4 space-y-3">
                <div className="flex items-center justify-between">
                  <div className="flex items-center gap-2.5">
                    <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-blue-50 text-blue-600">
                      <Icon className="h-4 w-4" />
                    </div>
                    <span className="text-sm font-medium text-slate-700">
                      {card.title}
                    </span>
                  </div>
                  <StatusPill label={card.value} tone={card.tone} />
                </div>
                <p className="text-xs text-slate-500">{card.subtext}</p>
              </div>
            );
          })}
        </div>
      </section>

      {/* Human Detection & Alerts Overview */}
      <section className="grid grid-cols-1 md:grid-cols-3 gap-4">
        <div className="ice-card rounded-2xl p-5 flex items-center justify-between">
          <div>
            <p className="text-xs text-slate-500">Detection Status</p>
            <p className="mt-1 text-base font-bold text-slate-900">
              {detStatus?.config?.person_detection_enabled
                ? 'Person AI Enabled'
                : 'Visibility Only'}
            </p>
            <p className="text-[11px] text-slate-500">
              {detStatus?.config?.available_modes?.[detStatus.config.operating_mode] ??
                'Mode 2 — Human Detection'}
            </p>
          </div>
          <StatusPill
            label={detStatus?.config?.person_detection_enabled ? 'Active' : 'Standby'}
            tone={detStatus?.config?.person_detection_enabled ? 'success' : 'neutral'}
          />
        </div>

        <div className="ice-card rounded-2xl p-5 flex items-center justify-between">
          <div>
            <p className="text-xs text-slate-500">Current People Count</p>
            <p className="mt-1 text-2xl font-bold text-blue-700">
              {detStatus?.latest?.current_people_count ?? 0}
            </p>
            <p className="text-[11px] text-slate-500">
              Unique in session: {detStatus?.latest?.tracking?.unique_tracked_people ?? 0}
            </p>
          </div>
          <div className="flex h-11 w-11 items-center justify-center rounded-2xl bg-blue-50 text-blue-600">
            <Users className="h-5 w-5" />
          </div>
        </div>

        <Link
          to="/alerts"
          className="ice-card rounded-2xl p-5 flex items-center justify-between hover:border-blue-300 transition"
        >
          <div className="min-w-0 pr-3">
            <p className="text-xs text-slate-500">Latest Alert</p>
            <p className="mt-1 text-sm font-semibold text-slate-900 truncate">
              {recentAlerts[0]?.message || 'No alerts recorded'}
            </p>
            <p className="text-[11px] text-blue-600 font-medium">
              Open Alerts & History →
            </p>
          </div>
          <div className="flex h-11 w-11 items-center justify-center rounded-2xl bg-blue-50 text-blue-600 shrink-0">
            <Bell className="h-5 w-5" />
          </div>
        </Link>
      </section>

      {/* Recent Results + 3 Step Guide */}
      <section className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <div className="lg:col-span-2 ice-card rounded-2xl p-6 space-y-4">
          <div className="flex items-center justify-between">
            <h3 className="text-lg font-semibold text-slate-900">
              Recent Processed Videos
            </h3>
            <Link
              to="/results"
              className="text-xs font-semibold text-blue-600 hover:text-blue-700"
            >
              View All Results →
            </Link>
          </div>

          {results.length === 0 ? (
            <div className="ice-panel rounded-2xl p-6 text-center space-y-2">
              <p className="text-sm font-medium text-slate-800">
                No processed videos yet.
              </p>
              <p className="text-xs text-slate-600">
                Upload a video to start your first enhancement.
              </p>
            </div>
          ) : (
            <div className="divide-y divide-slate-100">
              {results.slice(0, 4).map((item) => (
                <div
                  key={item.id}
                  className="py-3 flex flex-wrap items-center justify-between gap-3"
                >
                  <div>
                    <p className="text-sm font-medium text-slate-900">
                      {item.filename}
                    </p>
                    <p className="text-xs text-slate-500">
                      {item.width && item.height ? `${item.width}×${item.height}` : 'Resolution N/A'} •{' '}
                      {item.frame_count ?? 0} frames •{' '}
                      {formatBytes(item.output_size_bytes)}
                    </p>
                  </div>
                  <Link
                    to={`/results?id=${encodeURIComponent(item.id)}`}
                    className="rounded-xl border border-blue-200 bg-blue-50 px-3 py-1.5 text-xs font-semibold text-blue-700 hover:bg-blue-100 transition"
                  >
                    Compare
                  </Link>
                </div>
              ))}
            </div>
          )}
        </div>

        <div className="ice-panel rounded-2xl p-6 space-y-4">
          <h3 className="text-lg font-semibold text-slate-900">
            How It Works in 3 Steps
          </h3>
          <ol className="space-y-3 text-sm text-slate-700">
            <li className="flex items-start gap-3">
              <CheckCircle2 className="h-5 w-5 text-blue-600 shrink-0 mt-0.5" />
              <span>
                <strong>1. Select a video or camera</strong> — Upload a video
                file or turn on your laptop webcam.
              </span>
            </li>
            <li className="flex items-start gap-3">
              <CheckCircle2 className="h-5 w-5 text-blue-600 shrink-0 mt-0.5" />
              <span>
                <strong>2. AI processes the scenes</strong> — SmokeNet-Lite
                cleans haze frame by frame on your GPU.
              </span>
            </li>
            <li className="flex items-start gap-3">
              <CheckCircle2 className="h-5 w-5 text-blue-600 shrink-0 mt-0.5" />
              <span>
                <strong>3. Compare and download</strong> — Inspect before and
                after results and save your enhanced video.
              </span>
            </li>
          </ol>
        </div>
      </section>

      {/* Connect Your Phone (Browser Camera via HTTPS — No APK Required) */}
      <section className="ice-card rounded-2xl p-6">
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-6">
          <div className="space-y-3 flex-1 min-w-0">
            <div className="flex flex-wrap items-center gap-2.5">
              <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-blue-50 text-blue-600 shrink-0">
                <Smartphone className="h-5 w-5" />
              </div>
              <div>
                <h3 className="text-lg font-semibold text-slate-900">
                  Connect Your Phone
                </h3>
                <p className="text-xs text-slate-500">
                  Use Android Chrome directly — no APK installation required
                </p>
              </div>
              <StatusPill
                label={serverConnected ? 'Backend Connected' : 'Backend Offline'}
                tone={serverConnected ? 'success' : 'error'}
              />
            </div>

            {(() => {
              const lanIp = systemStatus?.lan_ipv4;
              const pagePort =
                typeof window !== 'undefined' && window.location.port
                  ? window.location.port
                  : '5173';
              const mobileUrl = lanIp
                ? `https://${lanIp}:${pagePort}/mobile-camera`
                : null;
              return (
                <div className="space-y-2.5 text-sm text-slate-700">
                  <div className="flex flex-wrap items-center gap-2 text-xs">
                    <span className="font-semibold text-slate-600">
                      Laptop Network Address:
                    </span>
                    <code className="rounded-lg bg-slate-100 px-2.5 py-1 font-mono text-slate-900">
                      {lanIp || 'Not detected yet'}
                    </code>
                  </div>
                  <div className="flex flex-wrap items-center gap-2 text-xs">
                    <span className="font-semibold text-slate-600">
                      Mobile Camera URL (HTTPS):
                    </span>
                    <code className="rounded-lg bg-blue-50 px-2.5 py-1 font-mono text-blue-800 break-all">
                      {mobileUrl || 'Connect backend to detect laptop Wi-Fi IP'}
                    </code>
                  </div>
                  <ol className="list-decimal list-inside space-y-1 text-xs text-slate-600 pt-1">
                    <li>Keep both your laptop and phone on the same private Wi-Fi.</li>
                    <li>Enable the trusted local HTTPS certificate (see <code>README.md</code>).</li>
                    <li>Open the HTTPS URL above (or scan the QR code) in Android Chrome.</li>
                    <li>Enter the connection token if enabled, tap <strong>Connect</strong>, then <strong>Start Camera</strong>.</li>
                  </ol>
                  <p className="text-[11px] text-slate-500">
                    For security, the QR code contains only the page link — never your API token.
                  </p>
                  <div className="pt-1 flex flex-wrap gap-2">
                    <Link
                      to="/mobile-camera"
                      className="inline-flex items-center gap-1.5 rounded-xl border border-blue-200 bg-blue-50 px-3.5 py-2 text-xs font-semibold text-blue-700 hover:bg-blue-100 transition"
                    >
                      Open Mobile Camera Page
                    </Link>
                    <Link
                      to="/live-camera"
                      className="inline-flex items-center gap-1.5 rounded-xl border border-slate-200 bg-white px-3.5 py-2 text-xs font-semibold text-slate-700 hover:bg-slate-50 transition"
                    >
                      View Live Streams
                    </Link>
                  </div>
                </div>
              );
            })()}
          </div>

          {systemStatus?.lan_ipv4 && (
            <div className="flex flex-col items-center gap-2 rounded-2xl border border-blue-100 bg-white p-4 shadow-xs shrink-0 self-start md:self-center">
              <QRCodeSVG
                value={`https://${systemStatus.lan_ipv4}:${
                  typeof window !== 'undefined' && window.location.port
                    ? window.location.port
                    : '5173'
                }/mobile-camera`}
                size={128}
                level="M"
              />
              <span className="text-[11px] font-medium text-slate-600">
                Scan on Android Chrome
              </span>
            </div>
          )}
        </div>
      </section>
    </motion.div>
  );
};
