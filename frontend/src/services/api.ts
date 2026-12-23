import type {
  AlertsListResponse,
  DetectionAnalysisSnapshot,
  DetectionStatusResponse,
  EvaluationSummaryResponse,
  FacesLatestResponse,
  GpuStatusResponse,
  HealthResponse,
  ImageAnalysisResponse,
  ModelStatusResponse,
  PipelineConfigState,
  StorageStatusResponse,
  SystemStatusResponse,
} from '../types/api';

const BASE_URL_KEY = 'smokevision_api_base_url';
const TOKEN_KEY = 'smokevision_api_token';
const ENV_BASE_URL = (
  (import.meta.env.VITE_API_BASE_URL as string | undefined) || ''
)
  .trim()
  .replace(/\/+$/, '');

export class ApiError extends Error {
  status: number;
  detail: string;

  constructor(status: number, detail: string) {
    super(detail);
    this.name = 'ApiError';
    this.status = status;
    this.detail = detail;
  }
}

export function getApiBaseUrl(): string {
  const isHttpsPage =
    typeof window !== 'undefined' && window.location.protocol === 'https:';
  try {
    const saved = localStorage.getItem(BASE_URL_KEY);
    if (saved && saved.trim()) {
      const normalized = saved.trim().replace(/\/+$/, '');
      if (!(isHttpsPage && normalized.startsWith('http://'))) {
        return normalized;
      }
    }
  } catch {
    // ignore storage errors
  }
  if (ENV_BASE_URL && !(isHttpsPage && ENV_BASE_URL.startsWith('http://'))) {
    return ENV_BASE_URL;
  }
  // Same-origin by default: works seamlessly in both Production (FastAPI serving dist)
  // and Development (Vite proxy forwarding to dynamically selected backend port).
  if (typeof window !== 'undefined' && window.location.origin) {
    return window.location.origin;
  }
  return '';
}

export function setApiBaseUrl(url: string): string {
  const normalized = url.trim().replace(/\/+$/, '');
  try {
    if (normalized) {
      localStorage.setItem(BASE_URL_KEY, normalized);
    } else {
      localStorage.removeItem(BASE_URL_KEY);
    }
  } catch {
    // ignore storage errors
  }
  return getApiBaseUrl();
}

export function resetApiBaseUrl(): string {
  return setApiBaseUrl('');
}

export function getApiToken(): string {
  try {
    return sessionStorage.getItem(TOKEN_KEY) || '';
  } catch {
    return '';
  }
}

export function setApiToken(token: string): void {
  try {
    if (token.trim()) {
      sessionStorage.setItem(TOKEN_KEY, token.trim());
    } else {
      sessionStorage.removeItem(TOKEN_KEY);
    }
  } catch {
    // ignore storage errors
  }
}

export function hasApiToken(): boolean {
  return getApiToken().length > 0;
}

export function buildApiUrl(path: string): string {
  const normalizedPath = path.startsWith('/') ? path : `/${path}`;
  return `${getApiBaseUrl()}${normalizedPath}`;
}

export function getAuthHeaders(): Record<string, string> {
  const token = getApiToken();
  return token ? { 'X-API-Token': token } : {};
}

export async function apiRequest<T>(
  path: string,
  options: RequestInit & { includeToken?: boolean; timeoutMs?: number } = {}
): Promise<T> {
  const { includeToken = false, timeoutMs = 10000, headers, ...rest } = options;
  const controller = new AbortController();
  const timer = window.setTimeout(() => controller.abort(), timeoutMs);

  try {
    const mergedHeaders: Record<string, string> = {
      ...(includeToken ? getAuthHeaders() : {}),
      ...(headers as Record<string, string> | undefined),
    };

    const res = await fetch(buildApiUrl(path), {
      ...rest,
      headers: mergedHeaders,
      signal: options.signal ?? controller.signal,
    });

    if (!res.ok) {
      let detail = `Request failed (${res.status})`;
      try {
        const body = (await res.json()) as { detail?: string; message?: string };
        detail = body.detail || body.message || detail;
      } catch {
        const text = await res.text().catch(() => '');
        if (text) detail = text.slice(0, 200);
      }
      throw new ApiError(res.status, detail);
    }

    return (await res.json()) as T;
  } catch (err) {
    if (err instanceof ApiError) {
      throw err;
    }
    if (err instanceof DOMException && err.name === 'AbortError') {
      throw new ApiError(0, 'Connection timed out while waiting for the AI server.');
    }
    throw new ApiError(
      0,
      'Could not reach the SmokeVision AI server. Make sure the backend is running.'
    );
  } finally {
    window.clearTimeout(timer);
  }
}

export const systemApi = {
  getHealth: () => apiRequest<HealthResponse>('/health', { timeoutMs: 4000 }),
  getSystemStatus: () => apiRequest<SystemStatusResponse>('/api/system/status', { timeoutMs: 5000 }),
  getModelStatus: () => apiRequest<ModelStatusResponse>('/api/model/status', { timeoutMs: 5000 }),
  getGpuStatus: () => apiRequest<GpuStatusResponse>('/system/gpu', { timeoutMs: 5000 }),
  getStorageStatus: (verifyCloud = false) =>
    apiRequest<StorageStatusResponse>(`/storage/status?verify_cloud=${verifyCloud}`, {
      timeoutMs: verifyCloud ? 10000 : 5000,
    }),
  setEnhancementEnabled: (enabled: boolean) =>
    apiRequest<ModelStatusResponse>('/api/processing/config', {
      method: 'POST',
      includeToken: true,
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ enhancement_enabled: enabled }),
    }),
  getEvaluationSummary: () =>
    apiRequest<EvaluationSummaryResponse>('/api/evaluation/summary', { timeoutMs: 6000 }),
  getDetectionStatus: () =>
    apiRequest<DetectionStatusResponse>('/api/detection/status', { timeoutMs: 5000 }),
  updateDetectionConfig: (patch: {
    operating_mode?: 'mode_1' | 'mode_2' | 'mode_3';
    smoke_enhancement_enabled?: boolean;
    person_detection_enabled?: boolean;
    person_tracking_enabled?: boolean;
    face_detection_enabled?: boolean;
    face_enhancement_enabled?: boolean;
    alerts_enabled?: boolean;
    confidence_threshold?: number;
    iou_threshold?: number;
    detection_source?: 'enhanced' | 'original';
  }) =>
    apiRequest<{ config: PipelineConfigState }>('/api/detection/config', {
      method: 'POST',
      includeToken: true,
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(patch),
    }),
  getLatestDetections: () =>
    apiRequest<DetectionAnalysisSnapshot>('/api/detection/latest', { timeoutMs: 4000 }),
  getLatestFaces: () =>
    apiRequest<FacesLatestResponse>('/api/faces/latest', { timeoutMs: 4000 }),
  getAlerts: (limit = 25) =>
    apiRequest<AlertsListResponse>(`/api/alerts?limit=${limit}`, { timeoutMs: 4000 }),
  clearAlerts: () =>
    apiRequest<{ cleared: boolean }>('/api/alerts/clear', {
      method: 'POST',
      includeToken: true,
    }),
  resetTracking: () =>
    apiRequest<{ reset: boolean }>('/api/tracking/reset', {
      method: 'POST',
      includeToken: true,
    }),
  analyzeSingleImage: (file: File) => {
    const formData = new FormData();
    formData.append('file', file);
    return apiRequest<ImageAnalysisResponse>('/api/detection/analyze-image', {
      method: 'POST',
      includeToken: true,
      timeoutMs: 30000,
      body: formData,
    });
  },
};
