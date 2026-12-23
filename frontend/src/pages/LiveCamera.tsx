import React, { useCallback, useEffect, useRef, useState } from 'react';
import { motion } from 'framer-motion';
import {
  AlertCircle,
  AlertTriangle,
  Camera,
  CameraOff,
  CheckCircle2,
  RefreshCw,
  Sliders,
  Smartphone,
  Sparkles,
  Video,
  Wifi,
} from 'lucide-react';
import { StatusPill } from '../components/StatusPill';
import { ApiError, systemApi } from '../services/api';
import { cameraService } from '../services/cameraService';

import type {
  CameraStatusResponse,
  DetectionAnalysisSnapshot,
  PipelineConfigState,
  StreamValidateResponse,
} from '../types/api';
interface LiveCameraProps {
  serverConnected: boolean | null;
  initialEnhancementEnabled: boolean;
  onRefreshStatus: () => void;
}

const VIRTUAL_CAMERA_RE = /(phone|link|droidcam|iriun|obs|virtual|epoccam|ivcam|snap)/i;

function pickPreferredCamera(devices: MediaDeviceInfo[]): string {
  if (devices.length === 0) return '';
  const physical = devices.find(
    (d) => d.label && !VIRTUAL_CAMERA_RE.test(d.label)
  );
  return (physical ?? devices[0]).deviceId;
}

function isMostlyDarkFrame(ctx: CanvasRenderingContext2D, width: number, height: number): boolean {
  try {
    const sampleW = Math.min(width, 160);
    const sampleH = Math.min(height, 90);
    const data = ctx.getImageData(0, 0, sampleW, sampleH).data;
    let sum = 0;
    let count = 0;
    for (let i = 0; i < data.length; i += 16) {
      const luma = 0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2];
      sum += luma;
      count += 1;
    }
    return count > 0 && sum / count < 12;
  } catch {
    return false;
  }
}

export const LiveCamera: React.FC<LiveCameraProps> = ({
  serverConnected,
  initialEnhancementEnabled,
  onRefreshStatus,
}) => {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const mediaStreamRef = useRef<MediaStream | null>(null);
  const intervalRef = useRef<number | null>(null);
  const inFlightRef = useRef(0);
  const activeRef = useRef(false);
  const darkFramesRef = useRef(0);
  const onRefreshStatusRef = useRef(onRefreshStatus);
  const backendSessionStartedRef = useRef(false);

  const [cameraSource, setCameraSource] = useState<'webcam' | 'ip_webcam'>('webcam');
  const [ipWebcamUrl, setIpWebcamUrl] = useState<string>('');
  const [validatingStream, setValidatingStream] = useState(false);
  const [validationResult, setValidationResult] = useState<StreamValidateResponse | null>(null);
  const [ipCamStatus, setIpCamStatus] = useState<CameraStatusResponse | null>(null);
  const [ipCamFps, setIpCamFps] = useState<number | null>(null);

  const [devices, setDevices] = useState<MediaDeviceInfo[]>([]);
  const [selectedDeviceId, setSelectedDeviceId] = useState<string>('');
  const [activeCameraLabel, setActiveCameraLabel] = useState<string>('');
  const [activeResolution, setActiveResolution] = useState<string>('');
  const [blackFrameWarning, setBlackFrameWarning] = useState(false);
  const [aiConfig, setAiConfig] = useState<PipelineConfigState | null>(null);
  const [aiLatest, setAiLatest] = useState<DetectionAnalysisSnapshot | null>(null);

  const [streaming, setStreaming] = useState(false);
  const [starting, setStarting] = useState(false);
  const [targetFps, setTargetFps] = useState(5);
  const [enhancementEnabled, setEnhancementEnabled] = useState(
    initialEnhancementEnabled
  );
  const [viewMode, setViewMode] = useState<
    'side_by_side' | 'enhanced' | 'original' | 'compare'
  >('side_by_side');
  const [streamKey, setStreamKey] = useState<number>(() => Date.now());
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [stats, setStats] = useState<{
    sent: number;
    dropped: number;
    inferenceMs: number | null;
    totalLatencyMs: number | null;
    warning: string | null;
  }>({
    sent: 0,
    dropped: 0,
    inferenceMs: null,
    totalLatencyMs: null,
    warning: null,
  });

  useEffect(() => {
    onRefreshStatusRef.current = onRefreshStatus;
  }, [onRefreshStatus]);

  useEffect(() => {
    setEnhancementEnabled(initialEnhancementEnabled);
  }, [initialEnhancementEnabled]);

  const refreshDevices = useCallback(async () => {
    if (!navigator.mediaDevices?.enumerateDevices) return;
    try {
      const list = await navigator.mediaDevices.enumerateDevices();
      const cams = list.filter((d) => d.kind === 'videoinput');
      setDevices(cams);
      setSelectedDeviceId((prev) => {
        if (prev && cams.some((c) => c.deviceId === prev)) return prev;
        return pickPreferredCamera(cams);
      });
    } catch {
      // ignore enumeration failures before permission grant
    }
  }, []);

  useEffect(() => {
    void refreshDevices();
    void systemApi
      .getDetectionStatus()
      .then((res) => {
        setAiConfig(res.config);
        setAiLatest(res.latest);
      })
      .catch(() => {});
  }, [refreshDevices]);

  useEffect(() => {
    if (!streaming) return;
    const id = window.setInterval(() => {
      void systemApi
        .getLatestDetections()
        .then((snap) => {
          setAiLatest(snap);
          if (cameraSource === 'ip_webcam') {
            setStats((prev) => ({
              ...prev,
              inferenceMs:
                typeof snap.latencies_ms?.smoke_enhancement_ms === 'number'
                  ? snap.latencies_ms.smoke_enhancement_ms
                  : prev.inferenceMs,
              totalLatencyMs:
                typeof snap.latencies_ms?.total_pipeline_ms === 'number'
                  ? snap.latencies_ms.total_pipeline_ms
                  : prev.totalLatencyMs,
            }));
          }
        })
        .catch(() => {});

      if (cameraSource === 'ip_webcam') {
        void cameraService
          .getStatus()
          .then((cam) => {
            setIpCamStatus(cam);
            if (cam.capture_resolution?.width && cam.capture_resolution?.height) {
              setActiveResolution(
                `${cam.capture_resolution.width}×${cam.capture_resolution.height}`
              );
            }
            setStats((prev) => ({
              ...prev,
              sent: cam.frames_received ?? prev.sent,
              dropped: cam.dropped_frames ?? prev.dropped,
            }));
            if (!cam.active && backendSessionStartedRef.current) {
              setStreaming(false);
              backendSessionStartedRef.current = false;
              if (cam.last_error) setErrorMsg(cam.last_error);
            }
          })
          .catch(() => {});

        void systemApi
          .getSystemStatus()
          .then((sys) => {
            if (typeof sys.performance?.avg_fps === 'number') {
              setIpCamFps(sys.performance.avg_fps);
            }
          })
          .catch(() => {});
      }
    }, 1500);
    return () => window.clearInterval(id);
  }, [streaming, cameraSource]);

  const handleModeChange = async (mode: 'mode_1' | 'mode_2' | 'mode_3') => {
    try {
      const res = await systemApi.updateDetectionConfig({ operating_mode: mode });
      setAiConfig(res.config);
      setEnhancementEnabled(res.config.smoke_enhancement_enabled);
    } catch (err) {
      setErrorMsg(
        err instanceof Error ? err.message : 'Failed to switch AI operating mode.'
      );
    }
  };

  const stopResources = useCallback(async (notifyBackend: boolean) => {
    activeRef.current = false;
    darkFramesRef.current = 0;
    setBlackFrameWarning(false);
    if (intervalRef.current !== null) {
      window.clearInterval(intervalRef.current);
      intervalRef.current = null;
    }
    if (mediaStreamRef.current) {
      mediaStreamRef.current.getTracks().forEach((track) => track.stop());
      mediaStreamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.pause();
      videoRef.current.srcObject = null;
    }
    inFlightRef.current = 0;
    setStreaming(false);
    setActiveCameraLabel('');
    setActiveResolution('');
    const shouldStopBackend = notifyBackend && backendSessionStartedRef.current;
    backendSessionStartedRef.current = false;
    if (shouldStopBackend) {
      try {
        await cameraService.stopSession();
      } catch {
        // ignore disconnect errors during teardown
      }
      onRefreshStatusRef.current();
    }
  }, []);

  useEffect(() => {
    return () => {
      void stopResources(true);
    };
  }, [stopResources]);

  const pushSingleFrame = useCallback(() => {
    if (!activeRef.current) return;
    if (inFlightRef.current >= 1) {
      setStats((prev) => ({ ...prev, dropped: prev.dropped + 1 }));
      return;
    }

    const videoEl = videoRef.current;
    const canvasEl = canvasRef.current;
    if (!videoEl || !canvasEl || videoEl.readyState < 2 || videoEl.videoWidth === 0) {
      return;
    }

    canvasEl.width = videoEl.videoWidth;
    canvasEl.height = videoEl.videoHeight;
    const ctx = canvasEl.getContext('2d', { willReadFrequently: true });
    if (!ctx) return;

    ctx.drawImage(videoEl, 0, 0, canvasEl.width, canvasEl.height);

    // Detect completely dark / privacy-blocked frames without fabricating video
    if (isMostlyDarkFrame(ctx, canvasEl.width, canvasEl.height)) {
      darkFramesRef.current += 1;
      if (darkFramesRef.current >= 4) {
        setBlackFrameWarning(true);
      }
    } else {
      darkFramesRef.current = 0;
      setBlackFrameWarning(false);
    }

    canvasEl.toBlob(
      async (blob) => {
        if (!blob || !activeRef.current) return;
        if (inFlightRef.current >= 1) {
          setStats((prev) => ({ ...prev, dropped: prev.dropped + 1 }));
          return;
        }
        inFlightRef.current += 1;
        try {
          const resp = await cameraService.uploadFrameJpeg(blob, true);
          if (!activeRef.current) return;
          setStats((prev) => ({
            sent: resp.accepted ? prev.sent + 1 : prev.sent,
            dropped: resp.accepted ? prev.dropped : prev.dropped + 1,
            inferenceMs:
              typeof resp.inference_ms === 'number'
                ? resp.inference_ms
                : prev.inferenceMs,
            totalLatencyMs:
              typeof resp.total_latency_ms === 'number'
                ? resp.total_latency_ms
                : prev.totalLatencyMs,
            warning: resp.warning ?? null,
          }));
        } catch (err) {
          if (!activeRef.current) return;
          if (err instanceof ApiError && err.status === 401) {
            setErrorMsg(
              'Security token required for LAN camera upload. Enter it in Settings.'
            );
            void stopResources(false);
          } else {
            setErrorMsg(
              err instanceof Error
                ? err.message
                : 'Failed to send camera frame to AI server.'
            );
          }
        } finally {
          inFlightRef.current = Math.max(0, inFlightRef.current - 1);
        }
      },
      'image/jpeg',
      0.85
    );
  }, [stopResources]);

  const acquireCameraStream = async (preferredId: string): Promise<MediaStream> => {
    const baseVideo: MediaTrackConstraints = {
      width: { ideal: 1280 },
      height: { ideal: 720 },
    };

    if (preferredId) {
      try {
        return await navigator.mediaDevices.getUserMedia({
          video: { ...baseVideo, deviceId: { exact: preferredId } },
          audio: false,
        });
      } catch (err) {
        if (!(err instanceof DOMException && err.name === 'OverconstrainedError')) {
          throw err;
        }
        return await navigator.mediaDevices.getUserMedia({
          video: { deviceId: { exact: preferredId } },
          audio: false,
        });
      }
    }

    try {
      return await navigator.mediaDevices.getUserMedia({
        video: baseVideo,
        audio: false,
      });
    } catch (err) {
      if (!(err instanceof DOMException && err.name === 'OverconstrainedError')) {
        throw err;
      }
      return await navigator.mediaDevices.getUserMedia({
        video: true,
        audio: false,
      });
    }
  };

  const handleStartCamera = async (overrideDeviceId?: string) => {
    setErrorMsg(null);
    setBlackFrameWarning(false);
    darkFramesRef.current = 0;

    if (!navigator.mediaDevices?.getUserMedia) {
      setErrorMsg(
        'Your browser does not support webcam access on this address. Open the app via http://localhost:5173 or http://127.0.0.1:5173.'
      );
      return;
    }

    setStarting(true);
    try {
      const targetId = overrideDeviceId ?? selectedDeviceId;
      const mediaStream = await acquireCameraStream(targetId);
      mediaStreamRef.current = mediaStream;

      const track = mediaStream.getVideoTracks()[0];
      const trackSettings = track?.getSettings?.();
      setActiveCameraLabel(track?.label || 'Default Camera');
      if (trackSettings?.width && trackSettings?.height) {
        setActiveResolution(`${trackSettings.width}×${trackSettings.height}`);
      }
      if (trackSettings?.deviceId) {
        setSelectedDeviceId(trackSettings.deviceId);
      }

      // Refresh device labels now that permission has been granted
      void refreshDevices();

      const videoEl = videoRef.current;
      if (videoEl) {
        if (videoEl.srcObject !== mediaStream) {
          videoEl.srcObject = mediaStream;
        }
        if (videoEl.readyState < 1) {
          await new Promise<void>((resolve) => {
            const onReady = () => {
              videoEl.removeEventListener('loadedmetadata', onReady);
              resolve();
            };
            videoEl.addEventListener('loadedmetadata', onReady, { once: true });
            window.setTimeout(resolve, 2000);
          });
        }
        try {
          await videoEl.play();
        } catch (playErr) {
          if (!(playErr instanceof DOMException && playErr.name === 'AbortError')) {
            throw playErr;
          }
        }
        if (videoEl.videoWidth > 0 && videoEl.videoHeight > 0) {
          setActiveResolution(`${videoEl.videoWidth}×${videoEl.videoHeight}`);
        }
      }

      await cameraService.startPushSession(targetFps, enhancementEnabled);
      backendSessionStartedRef.current = true;

      setStats({
        sent: 0,
        dropped: 0,
        inferenceMs: null,
        totalLatencyMs: null,
        warning: null,
      });
      activeRef.current = true;
      setStreaming(true);
      setStreamKey(Date.now());
      onRefreshStatusRef.current();

      const periodMs = Math.max(80, Math.round(1000 / targetFps));
      intervalRef.current = window.setInterval(pushSingleFrame, periodMs);
    } catch (err) {
      await stopResources(false);
      if (err instanceof ApiError && err.status === 401) {
        setErrorMsg(
          'Authentication token required in LAN mode. Open Settings and enter your API token.'
        );
      } else if (err instanceof DOMException && err.name === 'NotAllowedError') {
        setErrorMsg(
          'Camera permission was denied. Click the camera icon in your browser address bar, choose Allow, and try again.'
        );
      } else if (err instanceof DOMException && err.name === 'NotFoundError') {
        setErrorMsg(
          'No camera device was detected. Connect a webcam or check Windows Device Manager.'
        );
      } else if (err instanceof DOMException && err.name === 'NotReadableError') {
        setErrorMsg(
          'This camera is busy or blocked by another app (Zoom, Teams, Camera app, or a virtual camera driver). Close other camera apps or pick another device above.'
        );
      } else {
        setErrorMsg(
          err instanceof Error
            ? err.message
            : 'Could not start live camera session.'
        );
      }
    } finally {
      setStarting(false);
    }
  };

  const handleDeviceChange = async (newDeviceId: string) => {
    setSelectedDeviceId(newDeviceId);
    if (streaming) {
      await stopResources(false);
      await handleStartCamera(newDeviceId);
    }
  };

  const handleSourceSwitch = async (nextSource: 'webcam' | 'ip_webcam') => {
    if (nextSource === cameraSource) return;
    if (streaming) {
      await stopResources(true);
    }
    setErrorMsg(null);
    setValidationResult(null);
    setIpCamStatus(null);
    setIpCamFps(null);
    setCameraSource(nextSource);
  };

  const handleValidateIpWebcam = async () => {
    setErrorMsg(null);
    setValidationResult(null);
    setValidatingStream(true);
    try {
      const res = await cameraService.validateIpWebcam(ipWebcamUrl);
      setValidationResult(res);
      if (!res.valid) {
        setErrorMsg(res.message);
      }
    } catch (err) {
      setErrorMsg(
        err instanceof Error ? err.message : 'Failed to validate phone stream URL.'
      );
    } finally {
      setValidatingStream(false);
    }
  };

  const handleStartIpWebcam = async () => {
    setErrorMsg(null);
    setStarting(true);
    try {
      const cam = await cameraService.startIpWebcamSession(
        ipWebcamUrl,
        targetFps,
        enhancementEnabled
      );
      backendSessionStartedRef.current = true;
      setIpCamStatus(cam);
      setActiveCameraLabel(cam.source || 'Android IP Webcam');
      if (cam.capture_resolution?.width && cam.capture_resolution?.height) {
        setActiveResolution(
          `${cam.capture_resolution.width}×${cam.capture_resolution.height}`
        );
      }
      setStats({
        sent: cam.frames_received ?? 0,
        dropped: cam.dropped_frames ?? 0,
        inferenceMs: null,
        totalLatencyMs: null,
        warning: null,
      });
      setIpCamFps(null);
      setStreaming(true);
      setStreamKey(Date.now());
      onRefreshStatusRef.current();
    } catch (err) {
      await stopResources(false);
      setErrorMsg(
        err instanceof Error
          ? err.message
          : 'Could not connect to Android IP Webcam stream.'
      );
    } finally {
      setStarting(false);
    }
  };

  const handleToggleEnhancement = async () => {
    const next = !enhancementEnabled;
    try {
      await systemApi.setEnhancementEnabled(next);
      setEnhancementEnabled(next);
      onRefreshStatus();
    } catch (err) {
      setErrorMsg(
        err instanceof Error ? err.message : 'Failed to update enhancement switch.'
      );
    }
  };

  const isVirtualActive = Boolean(
    activeCameraLabel && VIRTUAL_CAMERA_RE.test(activeCameraLabel)
  );

  return (
    <motion.div
      initial={{ opacity: 0, y: 8 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.2 }}
      className="space-y-6"
    >
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="text-2xl font-bold text-slate-900">Use Laptop Camera</h2>
          <p className="mt-1 text-sm text-slate-600">
            Stream your laptop webcam to the local AI model and compare original
            vs enhanced video live.
          </p>
        </div>
        <StatusPill
          label={
            streaming
              ? `Camera Active${activeResolution ? ` • ${activeResolution}` : ''}`
              : 'Camera Ready to Start'
          }
          tone={streaming ? 'success' : 'neutral'}
        />
      </div>

      {errorMsg && (
        <div className="rounded-2xl border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-800 flex items-start gap-3">
          <AlertCircle className="h-5 w-5 shrink-0 mt-0.5" />
          <span>{errorMsg}</span>
        </div>
      )}

      {(blackFrameWarning || isVirtualActive) && streaming && (
        <div className="rounded-2xl border border-amber-200 bg-amber-50 px-4 py-3 text-sm text-amber-900 flex items-start gap-3">
          <AlertTriangle className="h-5 w-5 text-amber-600 shrink-0 mt-0.5" />
          <div className="space-y-1">
            <p className="font-semibold">
              {blackFrameWarning
                ? 'Camera is sending a black or blocked frame'
                : 'Virtual / phone camera detected'}
              {activeCameraLabel ? ` (${activeCameraLabel})` : ''}
            </p>
            <p className="text-xs text-amber-800 leading-relaxed">
              If you see a black screen or a crossed-out phone icon, your browser
              opened a disconnected virtual phone camera or a privacy-blocked
              webcam. Choose your real laptop webcam in the{' '}
              <strong>Camera Device</strong> dropdown below, open any lens
              privacy shutter, or check the camera key (F8 / F10 / Fn).
            </p>
          </div>
        </div>
      )}

      {/* Hidden capture elements */}
      <video ref={videoRef} playsInline muted className="hidden" />
      <canvas ref={canvasRef} className="hidden" />

      {/* Camera Source Selector + Controls */}
      <section className="ice-card rounded-2xl p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3 pb-3 border-b border-slate-100">
          <div className="flex items-center gap-2">
            <span className="text-xs font-semibold text-slate-700">
              Camera Source:
            </span>
            <div className="inline-flex rounded-xl border border-slate-200 bg-slate-50 p-1">
              <button
                type="button"
                onClick={() => void handleSourceSwitch('webcam')}
                className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
                  cameraSource === 'webcam'
                    ? 'bg-white text-blue-700 shadow-xs'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                <Camera className="h-3.5 w-3.5" />
                Laptop Webcam
              </button>
              <button
                type="button"
                onClick={() => void handleSourceSwitch('ip_webcam')}
                className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
                  cameraSource === 'ip_webcam'
                    ? 'bg-white text-blue-700 shadow-xs'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                <Smartphone className="h-3.5 w-3.5" />
                Android IP Webcam
              </button>
            </div>
          </div>

          {cameraSource === 'ip_webcam' && ipCamStatus && (
            <StatusPill
              label={
                ipCamStatus.connected
                  ? `Wi-Fi Connected${ipCamFps !== null ? ` • ${ipCamFps.toFixed(1)} FPS` : ''}`
                  : ipCamStatus.last_error || 'Disconnected'
              }
              tone={ipCamStatus.connected ? 'success' : 'warning'}
            />
          )}
        </div>

        <div className="flex flex-wrap items-center justify-between gap-4">
          <div className="flex flex-wrap items-center gap-3">
            {!streaming ? (
              <button
                type="button"
                disabled={
                  starting ||
                  serverConnected === false ||
                  (cameraSource === 'ip_webcam' && !ipWebcamUrl.trim())
                }
                onClick={() =>
                  void (cameraSource === 'ip_webcam'
                    ? handleStartIpWebcam()
                    : handleStartCamera())
                }
                className="inline-flex items-center gap-2 rounded-xl bg-blue-600 px-5 py-2.5 text-sm font-semibold text-white hover:bg-blue-700 disabled:bg-slate-300 transition"
              >
                <Camera className="h-4 w-4" />
                {starting
                  ? 'Connecting...'
                  : cameraSource === 'ip_webcam'
                    ? 'Start Phone Stream'
                    : 'Start Camera'}
              </button>
            ) : (
              <button
                type="button"
                onClick={() => void stopResources(true)}
                className="inline-flex items-center gap-2 rounded-xl bg-rose-600 px-5 py-2.5 text-sm font-semibold text-white hover:bg-rose-700 transition"
              >
                <CameraOff className="h-4 w-4" />
                {cameraSource === 'ip_webcam' ? 'Stop Phone Stream' : 'Stop Camera'}
              </button>
            )}

            <button
              type="button"
              disabled={serverConnected === false}
              onClick={handleToggleEnhancement}
              className={`inline-flex items-center gap-2 rounded-xl border px-4 py-2.5 text-sm font-medium transition ${
                enhancementEnabled
                  ? 'border-blue-300 bg-blue-50 text-blue-800'
                  : 'border-slate-200 bg-white text-slate-700'
              }`}
            >
              <Sparkles className="h-4 w-4" />
              AI Enhancement: {enhancementEnabled ? 'ON' : 'OFF'}
            </button>
          </div>

          <div className="flex flex-wrap items-center gap-4">
            <label className="flex items-center gap-2 text-xs font-medium text-slate-700">
              <Sliders className="h-4 w-4 text-slate-500" />
              <span>Target FPS: {targetFps}</span>
              <input
                type="range"
                min={2}
                max={10}
                value={targetFps}
                disabled={streaming}
                onChange={(e) => setTargetFps(Number(e.target.value))}
                className="w-24 accent-blue-600"
              />
            </label>

            <div className="inline-flex rounded-xl border border-slate-200 bg-slate-50 p-1">
              {(
                [
                  { id: 'side_by_side', label: 'Side-by-Side' },
                  { id: 'enhanced', label: 'Enhanced' },
                  { id: 'original', label: 'Original' },
                  { id: 'compare', label: 'Combined' },
                ] as const
              ).map((mode) => (
                <button
                  key={mode.id}
                  type="button"
                  onClick={() => setViewMode(mode.id)}
                  className={`rounded-lg px-2.5 py-1 text-xs font-semibold transition ${
                    viewMode === mode.id
                      ? 'bg-white text-blue-700 shadow-xs'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  {mode.label}
                </button>
              ))}
            </div>
          </div>
        </div>

        {/* Camera Device / IP Webcam Input Row */}
        {cameraSource === 'webcam' ? (
          <div className="flex flex-wrap items-center gap-3 pt-2 border-t border-slate-100">
            <label
              htmlFor="camera-device-select"
              className="text-xs font-semibold text-slate-700 whitespace-nowrap"
            >
              Camera Device:
            </label>
            <select
              id="camera-device-select"
              value={selectedDeviceId}
              onChange={(e) => void handleDeviceChange(e.target.value)}
              className="min-w-[220px] max-w-full flex-1 sm:flex-none rounded-xl border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-800 focus:border-blue-500 focus:outline-hidden"
            >
              {devices.length === 0 ? (
                <option value="">Default browser camera</option>
              ) : (
                devices.map((cam, idx) => (
                  <option key={cam.deviceId || idx} value={cam.deviceId}>
                    {cam.label || `Camera ${idx + 1}`}
                  </option>
                ))
              )}
            </select>
            <button
              type="button"
              onClick={() => void refreshDevices()}
              className="inline-flex items-center gap-1.5 rounded-xl border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50 transition"
            >
              <RefreshCw className="h-3.5 w-3.5" />
              Refresh Cameras
            </button>
            {activeCameraLabel && (
              <span className="text-xs text-slate-500 truncate">
                Active: <strong className="text-slate-700">{activeCameraLabel}</strong>
              </span>
            )}
          </div>
        ) : (
          <div className="space-y-2.5 pt-2 border-t border-slate-100">
            <div className="flex flex-wrap items-center gap-2.5">
              <label
                htmlFor="ip-webcam-url"
                className="text-xs font-semibold text-slate-700 whitespace-nowrap"
              >
                Phone Stream URL:
              </label>
              <input
                id="ip-webcam-url"
                type="url"
                value={ipWebcamUrl}
                disabled={streaming}
                onChange={(e) => {
                  setIpWebcamUrl(e.target.value);
                  setValidationResult(null);
                }}
                placeholder="http://192.168.1.5:8080/video"
                className="flex-1 min-w-[240px] rounded-xl border border-slate-300 bg-white px-3.5 py-2 text-xs font-mono text-slate-800 focus:border-blue-500 focus:outline-hidden disabled:bg-slate-50"
              />
              <button
                type="button"
                disabled={validatingStream || streaming || !ipWebcamUrl.trim() || serverConnected === false}
                onClick={() => void handleValidateIpWebcam()}
                className="inline-flex items-center gap-1.5 rounded-xl border border-blue-200 bg-blue-50 px-3.5 py-2 text-xs font-semibold text-blue-700 hover:bg-blue-100 disabled:opacity-50 transition"
              >
                <Wifi className="h-3.5 w-3.5" />
                {validatingStream ? 'Testing...' : 'Test Stream'}
              </button>
            </div>
            <p className="text-[11px] text-slate-500">
              Start <strong>IP Webcam</strong> on your Android phone, tap <strong>Start server</strong>, and paste the IPv4 URL ending with <code>/video</code> or <code>/videofeed</code>. No APK, USB cable, or HTTPS certificate needed.
            </p>
            {validationResult?.valid && (
              <div className="rounded-xl border border-emerald-200 bg-emerald-50 px-3 py-2 text-xs text-emerald-800 flex items-center gap-2">
                <CheckCircle2 className="h-4 w-4 text-emerald-600 shrink-0" />
                <span>{validationResult.message}</span>
              </div>
            )}
          </div>
        )}

        {/* AI Operating Mode Selector */}
        <div className="flex flex-wrap items-center gap-2 pt-2 border-t border-slate-100">
          <span className="text-xs font-semibold text-slate-700 mr-1">
            AI Mode:
          </span>
          {(
            [
              { id: 'mode_1', label: 'Mode 1: Basic Visibility' },
              { id: 'mode_2', label: 'Mode 2: Human Detection' },
              { id: 'mode_3', label: 'Mode 3: Complete AI Analysis' },
            ] as const
          ).map((m) => (
            <button
              key={m.id}
              type="button"
              disabled={serverConnected === false}
              onClick={() => void handleModeChange(m.id)}
              className={`rounded-xl border px-3 py-1.5 text-xs font-semibold transition ${
                aiConfig?.operating_mode === m.id
                  ? 'border-blue-600 bg-blue-600 text-white'
                  : 'border-slate-200 bg-white text-slate-700 hover:bg-blue-50'
              }`}
            >
              {m.label}
            </button>
          ))}
        </div>
      </section>

      {/* Real Measured Metrics Strip */}
      {streaming && (
        <section className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-8 gap-3">
          <div className="ice-card rounded-xl p-3.5">
            <p className="text-[11px] text-slate-500">Frames Sent</p>
            <p className="text-lg font-bold text-slate-900">{stats.sent}</p>
          </div>
          <div className="ice-card rounded-xl p-3.5">
            <p className="text-[11px] text-slate-500">Skipped Busy</p>
            <p className="text-lg font-bold text-slate-900">{stats.dropped}</p>
          </div>
          <div className="ice-card rounded-xl p-3.5">
            <p className="text-[11px] text-slate-500">Smoke AI</p>
            <p className="text-lg font-bold text-slate-900">
              {stats.inferenceMs !== null
                ? `${stats.inferenceMs.toFixed(1)} ms`
                : 'Waiting...'}
            </p>
          </div>
          <div className="ice-card rounded-xl p-3.5">
            <p className="text-[11px] text-slate-500">Total Delay</p>
            <p className="text-lg font-bold text-slate-900">
              {stats.totalLatencyMs !== null
                ? `${stats.totalLatencyMs.toFixed(1)} ms`
                : 'Waiting...'}
            </p>
          </div>
          <div className="ice-card rounded-xl p-3.5 border-blue-200">
            <p className="text-[11px] text-slate-500">Visible People</p>
            <p className="text-lg font-bold text-blue-700">
              {aiLatest?.current_people_count ?? 0}
            </p>
          </div>
          <div className="ice-card rounded-xl p-3.5">
            <p className="text-[11px] text-slate-500">Unique Session</p>
            <p className="text-lg font-bold text-slate-900">
              {aiLatest?.tracking?.unique_tracked_people ?? 0}
            </p>
          </div>
          <div className="ice-card rounded-xl p-3.5">
            <p className="text-[11px] text-slate-500">Detected Faces</p>
            <p className="text-lg font-bold text-slate-900">
              {aiLatest?.face_count ?? 0}
            </p>
          </div>
          <div className="ice-card rounded-xl p-3.5">
            <p className="text-[11px] text-slate-500">Person AI</p>
            <p className="text-lg font-bold text-slate-900">
              {typeof aiLatest?.latencies_ms?.person_detection_ms === 'number'
                ? `${aiLatest.latencies_ms.person_detection_ms.toFixed(1)} ms`
                : 'Off / Waiting'}
            </p>
          </div>
        </section>
      )}

      {stats.warning && streaming && (
        <div className="rounded-xl border border-blue-200 bg-blue-50 px-4 py-2 text-xs text-blue-900">
          {stats.warning}
        </div>
      )}

      {/* Live Video Area */}
      {!streaming ? (
        <div className="ice-panel rounded-3xl p-12 text-center space-y-3">
          <div className="mx-auto flex h-14 w-14 items-center justify-center rounded-2xl bg-white text-blue-600 shadow-xs">
            <Video className="h-7 w-7" />
          </div>
          <h3 className="text-lg font-semibold text-slate-900">
            Camera is currently off
          </h3>
          <p className="mx-auto max-w-md text-sm text-slate-600">
            Pick your camera above if you have more than one, then click{' '}
            <strong>Start Camera</strong> and allow webcam access. Only up to two
            frames are queued at once to keep your laptop responsive.
          </p>
        </div>
      ) : viewMode === 'side_by_side' ? (
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          <div className="ice-card rounded-2xl p-3 space-y-2">
            <p className="text-xs font-semibold text-slate-700">Original Feed</p>
            <img
              src={cameraService.getStreamUrl('original', streamKey)}
              alt="Original camera stream"
              className="w-full rounded-xl aspect-video object-contain bg-slate-100"
            />
          </div>
          <div className="ice-card rounded-2xl p-3 space-y-2 border-blue-200">
            <p className="text-xs font-semibold text-blue-700">
              AI Enhanced Feed
            </p>
            <img
              src={cameraService.getStreamUrl('enhanced', streamKey)}
              alt="AI enhanced camera stream"
              className="w-full rounded-xl aspect-video object-contain bg-slate-100"
            />
          </div>
        </div>
      ) : (
        <div className="ice-card rounded-2xl p-4 space-y-2">
          <p className="text-xs font-semibold text-blue-700">
            {viewMode === 'original'
              ? 'Original Live Stream'
              : viewMode === 'enhanced'
                ? 'AI Enhanced Live Stream'
                : 'Combined Comparison Stream'}
          </p>
          <img
            src={cameraService.getStreamUrl(viewMode, streamKey)}
            alt={`${viewMode} camera stream`}
            className="w-full max-h-[540px] rounded-xl object-contain bg-slate-100"
          />
        </div>
      )}
    </motion.div>
  );
};
