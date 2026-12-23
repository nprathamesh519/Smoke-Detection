import React, { useCallback, useEffect, useRef, useState } from 'react';
import { Link } from 'react-router-dom';
import {
  AlertCircle,
  AlertTriangle,
  ArrowLeft,
  Camera,
  CameraOff,
  CheckCircle2,
  Eye,
  Plug,
  RefreshCw,
  ShieldCheck,
} from 'lucide-react';
import { StatusPill, type PillTone } from '../components/StatusPill';

type SimpleConnectionStatus =
  | 'Not Connected'
  | 'Connecting...'
  | 'Connected'
  | 'Camera Ready'
  | 'Camera Running'
  | 'Sending Frames'
  | 'Connection Lost';

const STATUS_TONE: Record<SimpleConnectionStatus, PillTone> = {
  'Not Connected': 'neutral',
  'Connecting...': 'info',
  Connected: 'success',
  'Camera Ready': 'info',
  'Camera Running': 'success',
  'Sending Frames': 'success',
  'Connection Lost': 'error',
};

interface MobileStats {
  framesSent: number;
  framesProcessed: number | null;
  actualFps: number | null;
  inferenceMs: number | null;
}

function getDefaultConnectionFields() {
  if (typeof window !== 'undefined') {
    const isRemote =
      window.location.hostname !== 'localhost' &&
      window.location.hostname !== '127.0.0.1';
    if (isRemote) {
      return {
        address: window.location.hostname,
        port: window.location.port || (window.location.protocol === 'https:' ? '443' : '80'),
        useSameOrigin: true,
      };
    }
  }
  return {
    address: '127.0.0.1',
    port: '8000',
    useSameOrigin: false,
  };
}

export const MobileCamera: React.FC = () => {
  const defaults = getDefaultConnectionFields();

  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const mediaStreamRef = useRef<MediaStream | null>(null);
  const intervalRef = useRef<number | null>(null);
  const inFlightRef = useRef(0);
  const streamingRef = useRef(false);
  const connectedRef = useRef(false);
  const sendTimestampsRef = useRef<number[]>([]);

  // Connection settings (token kept in React memory only, never persisted to disk)
  const [laptopAddress, setLaptopAddress] = useState(defaults.address);
  const [backendPort, setBackendPort] = useState(defaults.port);
  const [apiToken, setApiToken] = useState('');
  const [useSameOrigin, setUseSameOrigin] = useState(defaults.useSameOrigin);

  // Status state
  const [status, setStatus] = useState<SimpleConnectionStatus>('Not Connected');
  const [backendLabel, setBackendLabel] = useState<'Not Connected' | 'Connected' | 'Connection Lost'>('Not Connected');
  const [modelStatusLabel, setModelStatusLabel] = useState<string>('Waiting for data');
  const [tokenRequired, setTokenRequired] = useState(false);

  // Camera state
  const [facingMode, setFacingMode] = useState<'environment' | 'user'>('environment');
  const [hasMultipleCameras, setHasMultipleCameras] = useState(false);
  const [cameraRunning, setCameraRunning] = useState(false);
  const [startingCamera, setStartingCamera] = useState(false);
  const [targetFps] = useState(5);

  // Feedback & real measurements
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [infoMsg, setInfoMsg] = useState<string | null>(null);
  const [stats, setStats] = useState<MobileStats>({
    framesSent: 0,
    framesProcessed: null,
    actualFps: null,
    inferenceMs: null,
  });

  const isInsecureRemoteHttp =
    typeof window !== 'undefined' &&
    !window.isSecureContext &&
    window.location.hostname !== 'localhost' &&
    window.location.hostname !== '127.0.0.1';

  const getTargetBaseUrl = useCallback(() => {
    if (useSameOrigin && typeof window !== 'undefined') {
      return window.location.origin;
    }
    const cleanHost = laptopAddress
      .trim()
      .replace(/^https?:\/\//i, '')
      .replace(/\/+$/, '');
    const proto =
      typeof window !== 'undefined' && window.location.protocol === 'https:'
        ? 'https'
        : 'http';
    const cleanPort = backendPort.trim();
    return cleanPort ? `${proto}://${cleanHost}:${cleanPort}` : `${proto}://${cleanHost}`;
  }, [useSameOrigin, laptopAddress, backendPort]);

  const stopCameraResources = useCallback(() => {
    streamingRef.current = false;
    if (intervalRef.current !== null) {
      window.clearInterval(intervalRef.current);
      intervalRef.current = null;
    }
    if (mediaStreamRef.current) {
      mediaStreamRef.current.getTracks().forEach((t) => t.stop());
      mediaStreamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.pause();
      videoRef.current.srcObject = null;
    }
    inFlightRef.current = 0;
    sendTimestampsRef.current = [];
    setCameraRunning(false);
    setStatus(connectedRef.current ? 'Connected' : 'Not Connected');
  }, []);

  useEffect(() => {
    const handleUnload = () => stopCameraResources();
    window.addEventListener('beforeunload', handleUnload);
    window.addEventListener('pagehide', handleUnload);
    return () => {
      window.removeEventListener('beforeunload', handleUnload);
      window.removeEventListener('pagehide', handleUnload);
      stopCameraResources();
    };
  }, [stopCameraResources]);

  const checkCameraCount = useCallback(async () => {
    if (!navigator.mediaDevices?.enumerateDevices) return;
    try {
      const devices = await navigator.mediaDevices.enumerateDevices();
      const cams = devices.filter((d) => d.kind === 'videoinput');
      setHasMultipleCameras(cams.length > 1);
    } catch {
      setHasMultipleCameras(false);
    }
  }, []);

  const handleConnect = async () => {
    setErrorMsg(null);
    setInfoMsg(null);
    setStatus('Connecting...');

    const baseUrl = getTargetBaseUrl();
    const controller = new AbortController();
    const timer = window.setTimeout(() => controller.abort(), 5000);

    try {
      const healthRes = await fetch(`${baseUrl}/health`, {
        signal: controller.signal,
      });
      if (!healthRes.ok) {
        throw new Error('Could not reach your laptop AI server.');
      }

      const modelRes = await fetch(`${baseUrl}/api/model/status`, {
        signal: controller.signal,
      });
      if (modelRes.ok) {
        const modelData = (await modelRes.json()) as {
          trained?: boolean;
          loaded?: boolean;
          model_name?: string;
        };
        if (modelData.trained && modelData.loaded) {
          setModelStatusLabel(`${modelData.model_name || 'SmokeNet-Lite'} Ready`);
        } else {
          setModelStatusLabel('Model Not Ready');
        }
      }

      // Check if LAN token is required without weakening security
      const sysRes = await fetch(`${baseUrl}/api/system/status`, {
        signal: controller.signal,
      });
      if (sysRes.ok) {
        const sysData = (await sysRes.json()) as { token_required?: boolean };
        setTokenRequired(Boolean(sysData.token_required));
      }

      connectedRef.current = true;
      setBackendLabel('Connected');
      setStatus(cameraRunning ? 'Camera Running' : 'Connected');
      setInfoMsg('Connected to your laptop AI server. Tap Start Camera to begin.');
    } catch {
      connectedRef.current = false;
      setBackendLabel('Connection Lost');
      setStatus('Connection Lost');
      setErrorMsg(
        'Could not connect to your laptop. Make sure both devices are on the same Wi-Fi, the laptop AI server is running, and you opened the HTTPS link from your laptop dashboard.'
      );
    } finally {
      window.clearTimeout(timer);
    }
  };

  const pushFrame = useCallback(() => {
    if (!streamingRef.current || !connectedRef.current) return;
    if (inFlightRef.current >= 2) return; // bounded max 2 in-flight uploads

    const videoEl = videoRef.current;
    const canvasEl = canvasRef.current;
    if (!videoEl || !canvasEl || videoEl.readyState < 2 || videoEl.videoWidth === 0) {
      return;
    }

    // Resize smoothly for mobile upload speed while preserving aspect ratio
    const maxW = 960;
    const scale = videoEl.videoWidth > maxW ? maxW / videoEl.videoWidth : 1;
    canvasEl.width = Math.round(videoEl.videoWidth * scale);
    canvasEl.height = Math.round(videoEl.videoHeight * scale);
    const ctx = canvasEl.getContext('2d');
    if (!ctx) return;

    ctx.drawImage(videoEl, 0, 0, canvasEl.width, canvasEl.height);
    canvasEl.toBlob(
      async (blob) => {
        if (!blob || !streamingRef.current || !connectedRef.current) return;
        if (inFlightRef.current >= 2) return;

        inFlightRef.current += 1;
        const headers: Record<string, string> = {
          'Content-Type': 'image/jpeg',
        };
        if (apiToken.trim()) {
          headers['X-API-Token'] = apiToken.trim();
        }

        try {
          const res = await fetch(`${getTargetBaseUrl()}/api/frames?sync=true`, {
            method: 'POST',
            headers,
            body: blob,
          });

          if (res.status === 401) {
            setErrorMsg('Connection token is incorrect. Check your token and try again.');
            stopCameraResources();
            return;
          }
          if (!res.ok) {
            throw new Error('Could not send camera video to your laptop.');
          }

          const data = (await res.json()) as {
            accepted?: boolean;
            frame_seq?: number;
            inference_ms?: number | null;
            enhancement_applied?: boolean;
          };

          if (!streamingRef.current) return;

          const now = performance.now();
          sendTimestampsRef.current.push(now);
          if (sendTimestampsRef.current.length > 12) {
            sendTimestampsRef.current.shift();
          }
          let fpsCalc: number | null = null;
          if (sendTimestampsRef.current.length >= 2) {
            const first = sendTimestampsRef.current[0];
            const last = sendTimestampsRef.current[sendTimestampsRef.current.length - 1];
            const spanSec = (last - first) / 1000;
            if (spanSec > 0) {
              fpsCalc = (sendTimestampsRef.current.length - 1) / spanSec;
            }
          }

          setBackendLabel('Connected');
          setStatus('Sending Frames');
          setStats((prev) => ({
            framesSent: data.accepted ? prev.framesSent + 1 : prev.framesSent,
            framesProcessed:
              typeof data.frame_seq === 'number'
                ? data.frame_seq
                : prev.framesProcessed,
            actualFps: fpsCalc !== null ? fpsCalc : prev.actualFps,
            inferenceMs:
              typeof data.inference_ms === 'number'
                ? data.inference_ms
                : prev.inferenceMs,
          }));
        } catch {
          if (!streamingRef.current) return;
          setBackendLabel('Connection Lost');
          setStatus('Connection Lost');
          setErrorMsg(
            'Lost connection while sending camera video to your laptop. Check Wi-Fi and tap Connect.'
          );
        } finally {
          inFlightRef.current = Math.max(0, inFlightRef.current - 1);
        }
      },
      'image/jpeg',
      0.8
    );
  }, [apiToken, getTargetBaseUrl, stopCameraResources]);

  const startCamera = useCallback(
    async (mode: 'environment' | 'user') => {
      setErrorMsg(null);
      setInfoMsg(null);

      if (!navigator.mediaDevices?.getUserMedia) {
        setErrorMsg(
          'Your phone browser blocked camera access. Open this page using the secure HTTPS link from your laptop dashboard.'
        );
        return;
      }

      setStartingCamera(true);
      try {
        // Stop any previous stream before switching cameras
        if (mediaStreamRef.current) {
          mediaStreamRef.current.getTracks().forEach((t) => t.stop());
          mediaStreamRef.current = null;
        }

        let stream: MediaStream;
        try {
          stream = await navigator.mediaDevices.getUserMedia({
            video: {
              facingMode: { ideal: mode },
              width: { ideal: 1280 },
              height: { ideal: 720 },
            },
            audio: false,
          });
        } catch (err) {
          if (err instanceof DOMException && err.name === 'OverconstrainedError') {
            stream = await navigator.mediaDevices.getUserMedia({
              video: true,
              audio: false,
            });
          } else {
            throw err;
          }
        }

        mediaStreamRef.current = stream;
        await checkCameraCount();

        const videoEl = videoRef.current;
        if (videoEl) {
          videoEl.srcObject = stream;
          await videoEl.play().catch((playErr) => {
            if (!(playErr instanceof DOMException && playErr.name === 'AbortError')) {
              throw playErr;
            }
          });
        }

        setCameraRunning(true);
        streamingRef.current = true;
        setStats({
          framesSent: 0,
          framesProcessed: null,
          actualFps: null,
          inferenceMs: null,
        });
        sendTimestampsRef.current = [];

        if (connectedRef.current) {
          setStatus('Camera Running');
          setInfoMsg('Sending camera video to your laptop.');
          const periodMs = Math.max(120, Math.round(1000 / targetFps));
          intervalRef.current = window.setInterval(pushFrame, periodMs);
        } else {
          setStatus('Camera Ready');
          setInfoMsg('Camera preview is ready. Tap Connect above to send video to your laptop.');
        }
      } catch (err) {
        stopCameraResources();
        if (err instanceof DOMException && err.name === 'NotAllowedError') {
          setErrorMsg(
            'Camera permission was denied. Allow camera access in Chrome settings and tap Start Camera again.'
          );
        } else if (err instanceof DOMException && err.name === 'NotFoundError') {
          setErrorMsg('No camera was found on this device.');
        } else if (err instanceof DOMException && err.name === 'NotReadableError') {
          setErrorMsg('Your camera is being used by another app. Close other camera apps and try again.');
        } else {
          setErrorMsg('Could not open the camera on this device.');
        }
      } finally {
        setStartingCamera(false);
      }
    },
    [checkCameraCount, pushFrame, stopCameraResources, targetFps]
  );

  const handleSwitchCamera = async () => {
    const nextMode = facingMode === 'environment' ? 'user' : 'environment';
    setFacingMode(nextMode);
    if (cameraRunning) {
      await startCamera(nextMode);
    }
  };

  return (
    <div className="min-h-screen bg-[#f4f8ff] text-slate-900 pb-10">
      {/* Compact Mobile Header */}
      <header className="sticky top-0 z-20 border-b border-blue-100 bg-white/95 backdrop-blur-md">
        <div className="mx-auto max-w-lg px-4 py-3.5 flex items-center justify-between gap-3">
          <div className="flex items-center gap-2.5 min-w-0">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-blue-600 text-white shrink-0">
              <Eye className="h-5 w-5" />
            </div>
            <div className="min-w-0">
              <h1 className="text-sm font-bold text-slate-900 truncate">
                SmokeVision Mobile Camera
              </h1>
              <p className="text-[11px] text-slate-500 truncate">
                Connect your phone camera to your laptop AI system.
              </p>
            </div>
          </div>
          <StatusPill label={status} tone={STATUS_TONE[status]} className="shrink-0" />
        </div>
      </header>

      <main className="mx-auto max-w-lg px-4 pt-5 space-y-5">
        {/* Back link for laptop users */}
        <Link
          to="/"
          className="inline-flex items-center gap-1.5 text-xs font-medium text-blue-700 hover:underline"
        >
          <ArrowLeft className="h-3.5 w-3.5" />
          Back to Laptop Dashboard
        </Link>

        {/* Secure HTTPS Notice (shown only when opened on insecure HTTP phone IP) */}
        {isInsecureRemoteHttp && (
          <div className="rounded-2xl border border-amber-300 bg-amber-50 p-4 text-xs text-amber-900 flex items-start gap-2.5">
            <AlertTriangle className="h-5 w-5 text-amber-600 shrink-0 mt-0.5" />
            <div className="space-y-1">
              <p className="font-semibold">Secure HTTPS link required for phone camera</p>
              <p className="leading-relaxed">
                Android Chrome blocks camera access on plain <code>http://</code> Wi-Fi links. Set up the local trusted certificate (<code>mkcert</code>) on your laptop and open the <code>https://</code> link shown on the laptop dashboard.
              </p>
            </div>
          </div>
        )}

        {errorMsg && (
          <div className="rounded-2xl border border-rose-200 bg-rose-50 p-4 text-sm text-rose-800 flex items-start gap-2.5">
            <AlertCircle className="h-5 w-5 shrink-0 mt-0.5" />
            <span>{errorMsg}</span>
          </div>
        )}

        {infoMsg && !errorMsg && (
          <div className="rounded-2xl border border-blue-200 bg-blue-50 p-3.5 text-xs text-blue-900 flex items-center gap-2">
            <CheckCircle2 className="h-4 w-4 text-blue-600 shrink-0" />
            <span>{infoMsg}</span>
          </div>
        )}

        {/* Section A — Connection */}
        <section className="ice-card rounded-2xl p-5 space-y-4">
          <div className="flex items-center gap-2">
            <Plug className="h-4 w-4 text-blue-600" />
            <h2 className="text-base font-semibold text-slate-900">Connection</h2>
          </div>

          <div className="grid grid-cols-3 gap-3">
            <div className="col-span-2 space-y-1">
              <label htmlFor="mc-host" className="text-xs font-medium text-slate-600">
                Laptop Address
              </label>
              <input
                id="mc-host"
                type="text"
                value={laptopAddress}
                onChange={(e) => {
                  setLaptopAddress(e.target.value);
                  setUseSameOrigin(false);
                }}
                placeholder="192.168.1.10"
                className="w-full rounded-xl border border-slate-300 bg-white px-3.5 py-2.5 text-sm focus:border-blue-500 focus:outline-hidden"
              />
            </div>

            <div className="space-y-1">
              <label htmlFor="mc-port" className="text-xs font-medium text-slate-600">
                Port
              </label>
              <input
                id="mc-port"
                type="text"
                value={backendPort}
                onChange={(e) => {
                  setBackendPort(e.target.value);
                  setUseSameOrigin(false);
                }}
                placeholder="5173"
                className="w-full rounded-xl border border-slate-300 bg-white px-3.5 py-2.5 text-sm focus:border-blue-500 focus:outline-hidden"
              />
            </div>
          </div>

          <div className="space-y-1">
            <label htmlFor="mc-token" className="text-xs font-medium text-slate-600">
              Connection Token {tokenRequired ? '(Required)' : '(If enabled on laptop)'}
            </label>
            <input
              id="mc-token"
              type="password"
              value={apiToken}
              onChange={(e) => setApiToken(e.target.value)}
              placeholder="Enter connection token"
              autoComplete="off"
              className="w-full rounded-xl border border-slate-300 bg-white px-3.5 py-2.5 text-sm focus:border-blue-500 focus:outline-hidden"
            />
          </div>

          <button
            type="button"
            onClick={() => void handleConnect()}
            className="w-full inline-flex items-center justify-center gap-2 rounded-xl bg-blue-600 px-5 py-3.5 text-base font-semibold text-white hover:bg-blue-700 active:scale-[0.99] transition"
          >
            <Plug className="h-5 w-5" />
            Connect
          </button>
        </section>

        {/* Section B — Camera */}
        <section className="ice-card rounded-2xl p-5 space-y-4">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2">
              <Camera className="h-4 w-4 text-blue-600" />
              <h2 className="text-base font-semibold text-slate-900">Camera</h2>
            </div>
            <button
              type="button"
              onClick={() => void handleSwitchCamera()}
              disabled={!hasMultipleCameras && cameraRunning}
              className="inline-flex items-center gap-1.5 rounded-xl border border-blue-200 bg-blue-50 px-3 py-1.5 text-xs font-semibold text-blue-700 hover:bg-blue-100 disabled:opacity-50 transition"
            >
              <RefreshCw className="h-3.5 w-3.5" />
              {facingMode === 'environment' ? 'Back Camera' : 'Front Camera'}
            </button>
          </div>

          {/* Live Preview */}
          <div className="relative overflow-hidden rounded-2xl border border-slate-200 bg-slate-900 aspect-[4/3] flex items-center justify-center">
            <video
              ref={videoRef}
              playsInline
              muted
              autoPlay
              className={`h-full w-full object-cover ${cameraRunning ? 'block' : 'hidden'}`}
            />
            {!cameraRunning && (
              <div className="text-center text-slate-300 px-6 space-y-2">
                <Camera className="h-10 w-10 mx-auto opacity-70" />
                <p className="text-sm font-medium">Camera preview will appear here</p>
                <p className="text-xs text-slate-400">
                  Tap Start Camera below and allow camera access.
                </p>
              </div>
            )}
          </div>
          <canvas ref={canvasRef} className="hidden" />

          <div className="grid grid-cols-1 gap-3">
            {!cameraRunning ? (
              <button
                type="button"
                disabled={startingCamera}
                onClick={() => void startCamera(facingMode)}
                className="w-full inline-flex items-center justify-center gap-2 rounded-xl bg-blue-600 px-5 py-4 text-base font-semibold text-white hover:bg-blue-700 disabled:bg-slate-300 transition"
              >
                <Camera className="h-5 w-5" />
                {startingCamera ? 'Opening Camera...' : 'Start Camera'}
              </button>
            ) : (
              <button
                type="button"
                onClick={stopCameraResources}
                className="w-full inline-flex items-center justify-center gap-2 rounded-xl bg-rose-600 px-5 py-4 text-base font-semibold text-white hover:bg-rose-700 transition"
              >
                <CameraOff className="h-5 w-5" />
                Stop Camera
              </button>
            )}
          </div>
        </section>

        {/* Section C — Real Processing Status */}
        <section className="ice-card rounded-2xl p-5 space-y-3">
          <h2 className="text-base font-semibold text-slate-900">Status</h2>
          <div className="grid grid-cols-2 gap-3 text-xs">
            <div className="ice-panel rounded-xl p-3">
              <p className="text-slate-500">Frames Sent</p>
              <p className="mt-0.5 text-base font-bold text-slate-900">
                {stats.framesSent}
              </p>
            </div>
            <div className="ice-panel rounded-xl p-3">
              <p className="text-slate-500">Frames Processed</p>
              <p className="mt-0.5 text-base font-bold text-slate-900">
                {stats.framesProcessed !== null ? stats.framesProcessed : 'Waiting for data'}
              </p>
            </div>
            <div className="ice-panel rounded-xl p-3">
              <p className="text-slate-500">Actual FPS</p>
              <p className="mt-0.5 text-base font-bold text-slate-900">
                {stats.actualFps !== null ? stats.actualFps.toFixed(1) : 'Waiting for data'}
              </p>
            </div>
            <div className="ice-panel rounded-xl p-3">
              <p className="text-slate-500">AI Processing Time</p>
              <p className="mt-0.5 text-base font-bold text-slate-900">
                {stats.inferenceMs !== null ? `${stats.inferenceMs.toFixed(1)} ms` : 'Waiting for data'}
              </p>
            </div>
            <div className="ice-panel rounded-xl p-3">
              <p className="text-slate-500">Laptop Connection</p>
              <p className="mt-0.5 font-semibold text-slate-900">{backendLabel}</p>
            </div>
            <div className="ice-panel rounded-xl p-3">
              <p className="text-slate-500">AI Model</p>
              <p className="mt-0.5 font-semibold text-slate-900">{modelStatusLabel}</p>
            </div>
          </div>
        </section>

        {/* Section D — Simple Information */}
        <section className="ice-panel rounded-2xl p-4 flex items-start gap-3 text-xs text-slate-700">
          <ShieldCheck className="h-5 w-5 text-blue-600 shrink-0 mt-0.5" />
          <p className="leading-relaxed">
            <strong>Your phone sends camera frames to your laptop.</strong> Your
            laptop performs the AI processing. Nothing is uploaded to the
            internet, and your connection token is kept in memory only.
          </p>
        </section>
      </main>
    </div>
  );
};
