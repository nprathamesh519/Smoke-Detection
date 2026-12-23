import { ApiError, apiRequest, buildApiUrl, getAuthHeaders } from './api';
import type {
  CameraStatusResponse,
  FrameUploadResponse,
  StreamValidateResponse,
} from '../types/api';

export const cameraService = {
  getStatus: () => apiRequest<CameraStatusResponse>('/api/camera/status', { timeoutMs: 4000 }),

  validateIpWebcam: (sourceUrl: string) =>
    apiRequest<StreamValidateResponse>('/api/camera/validate', {
      method: 'POST',
      includeToken: true,
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ source_url: sourceUrl }),
      timeoutMs: 12000,
    }),

  startIpWebcamSession: (
    sourceUrl: string,
    targetFps: number,
    enhancementEnabled: boolean
  ) =>
    apiRequest<CameraStatusResponse>('/api/camera/start', {
      method: 'POST',
      includeToken: true,
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        source_type: 'ip_webcam',
        source: sourceUrl,
        loop: false,
        target_fps: targetFps,
        enhancement_enabled: enhancementEnabled,
      }),
      timeoutMs: 15000,
    }),

  startPushSession: (targetFps: number, enhancementEnabled: boolean) =>
    apiRequest<CameraStatusResponse>('/api/camera/start', {
      method: 'POST',
      includeToken: true,
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        source_type: 'push',
        source: 'browser_webcam',
        loop: false,
        target_fps: targetFps,
        enhancement_enabled: enhancementEnabled,
      }),
      timeoutMs: 6000,
    }),

  stopSession: () =>
    apiRequest<CameraStatusResponse>('/api/camera/stop', {
      method: 'POST',
      includeToken: true,
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({}),
      timeoutMs: 5000,
    }),

  uploadFrameJpeg: async (blob: Blob, sync = true): Promise<FrameUploadResponse> => {
    const res = await fetch(buildApiUrl(`/api/frames?sync=${sync ? 'true' : 'false'}`), {
      method: 'POST',
      headers: {
        'Content-Type': 'image/jpeg',
        ...getAuthHeaders(),
      },
      body: blob,
    });

    if (!res.ok) {
      let detail = `Frame upload failed (${res.status})`;
      try {
        const data = (await res.json()) as { detail?: string };
        if (data.detail) detail = data.detail;
      } catch {
        // ignore parse failure
      }
      throw new ApiError(res.status, detail);
    }

    return (await res.json()) as FrameUploadResponse;
  },

  getStreamUrl: (mode: 'original' | 'enhanced' | 'compare', cacheBust?: number) => {
    const base = buildApiUrl(`/api/stream/${mode}`);
    return cacheBust ? `${base}?t=${cacheBust}` : base;
  },
};
