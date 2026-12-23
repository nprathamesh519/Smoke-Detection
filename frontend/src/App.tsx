import React, { useCallback, useEffect, useRef, useState } from 'react';
import { BrowserRouter, Navigate, Route, Routes } from 'react-router-dom';
import { ErrorBoundary } from './components/ErrorBoundary';
import { Layout } from './components/Layout';
import { systemApi } from './services/api';
import { videoService } from './services/videoService';
import { Alerts } from './pages/Alerts';
import { Dashboard } from './pages/Dashboard';
import { DetectionResults } from './pages/DetectionResults';
import { Help } from './pages/Help';
import { ImproveVideo } from './pages/ImproveVideo';
import { LiveCamera } from './pages/LiveCamera';
import { MobileCamera } from './pages/MobileCamera';
import { ModelPerformance } from './pages/ModelPerformance';
import { Results } from './pages/Results';
import { Settings } from './pages/Settings';
import type {
  BackendLifecycleState,
  GpuStatusResponse,
  HealthResponse,
  SavedResultItem,
  StorageStatusResponse,
  SystemStatusResponse,
} from './types/api';

const OFFLINE_BACKOFF_MS = [2000, 3000, 5000, 8000];

export const App: React.FC = () => {
  const [serverConnected, setServerConnected] = useState<boolean | null>(null);
  const [lifecycleState, setLifecycleState] =
    useState<BackendLifecycleState>('BACKEND_STARTING');
  const [startupMessage, setStartupMessage] = useState<string>(
    'Connecting to SmokeVision AI backend...'
  );
  const [lastConnectedAt, setLastConnectedAt] = useState<string | null>(null);
  const [startupDurationMs, setStartupDurationMs] = useState<number | null>(null);
  const [connectionError, setConnectionError] = useState<string | null>(null);
  const [retrying, setRetrying] = useState(false);

  const [systemStatus, setSystemStatus] = useState<SystemStatusResponse | null>(null);
  const [gpuStatus, setGpuStatus] = useState<GpuStatusResponse | null>(null);
  const [storageStatus, setStorageStatus] = useState<StorageStatusResponse | null>(null);
  const [results, setResults] = useState<SavedResultItem[]>([]);

  const backoffIndexRef = useRef(0);
  const consecutiveFailuresRef = useRef(0);
  const hasConnectedOnceRef = useRef(false);
  const telemetryTickRef = useRef(0);
  const timerRef = useRef<number | null>(null);
  const inflightRef = useRef(false);
  const mountedRef = useRef(true);

  const refreshResults = useCallback(async () => {
    try {
      const res = await videoService.listResults();
      if (mountedRef.current) setResults(res.results || []);
    } catch {
      // keep existing results on transient error
    }
  }, []);

  const loadFullTelemetry = useCallback(async () => {
    const [sysRes, gpuRes, storRes, listRes] = await Promise.allSettled([
      systemApi.getSystemStatus(),
      systemApi.getGpuStatus(),
      systemApi.getStorageStatus(false),
      videoService.listResults(),
    ]);

    if (!mountedRef.current) return;
    if (sysRes.status === 'fulfilled') setSystemStatus(sysRes.value);
    if (gpuRes.status === 'fulfilled') setGpuStatus(gpuRes.value);
    if (storRes.status === 'fulfilled') setStorageStatus(storRes.value);
    if (listRes.status === 'fulfilled') setResults(listRes.value.results || []);
  }, []);

  const checkHealthAndSync = useCallback(
    async (manual = false): Promise<number> => {
      if (inflightRef.current) return 2000;
      inflightRef.current = true;
      if (manual) setRetrying(true);

      try {
        const health: HealthResponse = await systemApi.getHealth();
        if (!mountedRef.current) return 12000;

        backoffIndexRef.current = 0;
        consecutiveFailuresRef.current = 0;
        hasConnectedOnceRef.current = true;
        setServerConnected(true);
        setConnectionError(null);
        setLastConnectedAt(new Date().toLocaleTimeString());
        if (typeof health.startup_duration_ms === 'number') {
          setStartupDurationMs(health.startup_duration_ms);
        }

        const rawState = (health.startup_state || '').toUpperCase();
        let nextState: BackendLifecycleState = 'BACKEND_READY';
        if (rawState === 'BACKEND_ERROR') {
          nextState = 'BACKEND_ERROR' as BackendLifecycleState;
        } else if (rawState === 'AI_MODELS_LOADING') {
          nextState = 'AI_MODELS_LOADING';
        } else if (rawState === 'AI_MODEL_ERROR' || health.last_error) {
          nextState = 'AI_MODEL_ERROR';
        } else if (
          rawState === 'AI_MODELS_READY' ||
          health.model_status === 'TRAINED'
        ) {
          nextState = 'AI_MODELS_READY';
        }

        setLifecycleState(nextState);
        setStartupMessage(
          health.startup_message ||
            (nextState === 'AI_MODELS_READY'
              ? 'AI models loaded and ready.'
              : 'Backend connected.')
        );

        // Fetch heavy telemetry on initial connect and every 5th poll (~60s) without blocking /health
        if (telemetryTickRef.current % 5 === 0) {
          void loadFullTelemetry();
        }
        telemetryTickRef.current += 1;

        return nextState === 'AI_MODELS_LOADING' ? 1500 : 12000;
      } catch (err) {
        if (!mountedRef.current) return 5000;
        consecutiveFailuresRef.current += 1;
        const shouldMarkOffline =
          manual || !hasConnectedOnceRef.current || consecutiveFailuresRef.current >= 3;

        if (shouldMarkOffline) {
          setServerConnected(false);
          setLifecycleState('BACKEND_OFFLINE');
          setStartupMessage('Waiting for SmokeVision AI backend...');
          setConnectionError(
            err instanceof Error
              ? err.message
              : 'Could not reach the SmokeVision AI server.'
          );
        }

        if (!shouldMarkOffline) {
          return 2000;
        }

        const idx = Math.min(
          backoffIndexRef.current,
          OFFLINE_BACKOFF_MS.length - 1
        );
        const nextDelay = OFFLINE_BACKOFF_MS[idx];
        backoffIndexRef.current = Math.min(
          backoffIndexRef.current + 1,
          OFFLINE_BACKOFF_MS.length - 1
        );
        return nextDelay;
      } finally {
        inflightRef.current = false;
        if (mountedRef.current && manual) setRetrying(false);
      }
    },
    [loadFullTelemetry]
  );

  const scheduleNextPoll = useCallback(
    (delayMs: number) => {
      if (timerRef.current !== null) {
        window.clearTimeout(timerRef.current);
      }
      timerRef.current = window.setTimeout(async () => {
        if (!mountedRef.current) return;
        const next = await checkHealthAndSync(false);
        if (mountedRef.current) scheduleNextPoll(next);
      }, delayMs);
    },
    [checkHealthAndSync]
  );

  const triggerManualRetry = useCallback(async () => {
    backoffIndexRef.current = 0;
    if (timerRef.current !== null) {
      window.clearTimeout(timerRef.current);
    }
    const next = await checkHealthAndSync(true);
    if (mountedRef.current) scheduleNextPoll(next);
  }, [checkHealthAndSync, scheduleNextPoll]);

  useEffect(() => {
    mountedRef.current = true;
    void (async () => {
      const next = await checkHealthAndSync(false);
      if (mountedRef.current) scheduleNextPoll(next);
    })();
    return () => {
      mountedRef.current = false;
      if (timerRef.current !== null) {
        window.clearTimeout(timerRef.current);
        timerRef.current = null;
      }
    };
  }, [checkHealthAndSync, scheduleNextPoll]);

  const modelReady = Boolean(
    systemStatus?.model?.trained && systemStatus?.model?.loaded
  );
  const gpuReady = Boolean(gpuStatus?.cuda_available);

  return (
    <ErrorBoundary>
      <BrowserRouter>
        <Routes>
          <Route path="/mobile-camera" element={<MobileCamera />} />

          <Route
            path="*"
            element={
              <Layout
                serverConnected={serverConnected}
                lifecycleState={lifecycleState}
                startupMessage={startupMessage}
                retrying={retrying}
                onRetryConnection={() => void triggerManualRetry()}
                modelReady={modelReady}
                gpuReady={gpuReady}
              >
                <Routes>
                  <Route
                    path="/"
                    element={
                      <Dashboard
                        systemStatus={systemStatus}
                        gpuStatus={gpuStatus}
                        storageStatus={storageStatus}
                        results={results}
                        serverConnected={serverConnected}
                        onRefresh={() => void triggerManualRetry()}
                      />
                    }
                  />
                  <Route
                    path="/improve-video"
                    element={
                      <ImproveVideo onJobCompleted={() => void refreshResults()} />
                    }
                  />
                  <Route
                    path="/live-camera"
                    element={
                      <LiveCamera
                        serverConnected={serverConnected}
                        initialEnhancementEnabled={
                          systemStatus?.enhancement_enabled ?? true
                        }
                        onRefreshStatus={() => void triggerManualRetry()}
                      />
                    }
                  />
                  <Route path="/detections" element={<DetectionResults />} />
                  <Route path="/alerts" element={<Alerts />} />
                  <Route
                    path="/results"
                    element={
                      <Results
                        results={results}
                        onRefresh={() => void refreshResults()}
                      />
                    }
                  />
                  <Route path="/performance" element={<ModelPerformance />} />
                  <Route
                    path="/settings"
                    element={
                      <Settings
                        systemStatus={systemStatus}
                        gpuStatus={gpuStatus}
                        storageStatus={storageStatus}
                        serverConnected={serverConnected}
                        lifecycleState={lifecycleState}
                        startupMessage={startupMessage}
                        lastConnectedAt={lastConnectedAt}
                        startupDurationMs={startupDurationMs}
                        connectionError={connectionError}
                        retrying={retrying}
                        onRefreshAll={triggerManualRetry}
                        onStorageUpdated={setStorageStatus}
                      />
                    }
                  />
                  <Route path="/help" element={<Help />} />
                  <Route path="*" element={<Navigate to="/" replace />} />
                </Routes>
              </Layout>
            }
          />
        </Routes>
      </BrowserRouter>
    </ErrorBoundary>
  );
};

export default App;
